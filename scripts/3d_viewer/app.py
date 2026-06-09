import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI()
STATIC_DIR = Path(__file__).parent / "static"
DESC_FILE = Path(__file__).parent / "scene_descriptions.json"


def load_descriptions() -> dict:
    if DESC_FILE.exists():
        with open(DESC_FILE) as f:
            return json.load(f)
    return {}


def scan_scenes(dirs: list[Path]) -> list[dict]:
    """Recursively find PLY files in given directories."""
    descs = load_descriptions()
    scenes = []
    seen = set()
    for root_dir in dirs:
        if not root_dir.is_dir():
            continue
        for ply in sorted(root_dir.rglob("*.ply")):
            if ply.name.endswith(".viewer_cache.ply"):
                continue
            real = ply.resolve()
            if real in seen:
                continue
            seen.add(real)
            rel = ply.relative_to(root_dir)
            parts = rel.parts
            if len(parts) >= 2:
                label = f"{root_dir.name}/{'/'.join(parts[:-1])}"
            else:
                label = f"{root_dir.name}/{ply.stem}"
            desc = descs.get(str(ply), {})
            entry = {
                "path": str(ply),
                "label": label,
                "size_mb": round(ply.stat().st_size / 1024 / 1024, 1),
                "description": desc.get("description", ""),
                "tags": desc.get("tags", []),
                "source": desc.get("source", ""),
                "has_preview": desc.get("preview") is not None and Path(desc.get("preview", "")).exists(),
            }
            scenes.append(entry)
    return scenes


def is_gsplat_ply(ply_path: Path) -> bool:
    with open(ply_path, "rb") as f:
        for _ in range(100):
            line = f.readline().decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            if line == "property float f_dc_0":
                return True
    return False


def load_scene_backend(ply_path: Path):
    """Load a PLY scene: preprocess for Three.js + optionally init GPU renderer."""
    gsplat_flag = is_gsplat_ply(ply_path)
    app.state.original_path = ply_path
    app.state.is_gsplat = gsplat_flag
    app.state.current_scene_path = str(ply_path)

    old_renderer = app.state.gsplat_renderer
    if old_renderer is not None:
        del old_renderer
        app.state.gsplat_renderer = None
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass

    if gsplat_flag and app.state.use_gpu:
        print(f"Loading GPU renderer for {ply_path.name}...")
        from gsplat_render_gpu import GSplatRendererGPU
        app.state.gsplat_renderer = GSplatRendererGPU(ply_path, device=app.state.gpu_device)

    app.state.serve_path = detect_and_preprocess(ply_path)
    mb = app.state.serve_path.stat().st_size / 1024 / 1024
    print(f"Scene loaded: {ply_path.name} ({mb:.1f} MB serve)")


def detect_and_preprocess(ply_path: Path) -> Path:
    """If PLY is 3DGS format, preprocess to standard colored PLY."""
    with open(ply_path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            header_lines.append(line)
            if line == "end_header":
                header_end = f.tell()
                break

        vertex_count = 0
        properties = []
        for line in header_lines:
            if line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
            elif line.startswith("property ") and not line.startswith("property list"):
                parts = line.split()
                properties.append((parts[2], parts[1]))

        prop_names = [n for n, _ in properties]

        if "f_dc_0" not in prop_names:
            print("Standard PLY format, serving as-is")
            return ply_path

        cache_path = ply_path.with_suffix(".viewer_cache.ply")
        if cache_path.exists() and cache_path.stat().st_mtime > ply_path.stat().st_mtime:
            sz = cache_path.stat().st_size / 1024 / 1024
            print(f"Using cached processed PLY: {cache_path} ({sz:.1f} MB)")
            return cache_path

        all_float = all(t == "float" for _, t in properties)
        if not all_float:
            print("Warning: mixed-type 3DGS PLY, serving without color conversion")
            return ply_path

        vertex_size = len(properties) * 4
        print(f"Converting 3DGS -> colored PLY ({vertex_count:,} vertices, {len(properties)} props/vertex)...")
        t0 = time.time()

        raw = f.read(vertex_count * vertex_size)

    data = np.frombuffer(raw, dtype="<f4").reshape(vertex_count, len(properties))

    xi = prop_names.index("x")
    fi = prop_names.index("f_dc_0")
    positions = data[:, xi : xi + 3]

    C0 = 0.28209479177387814
    colors_f = np.clip(data[:, fi : fi + 3] * C0 + 0.5, 0, 1)
    colors_u8 = (colors_f * 255).astype(np.uint8)

    out_dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    )
    out = np.empty(vertex_count, dtype=out_dtype)
    out["x"] = positions[:, 0]
    out["y"] = positions[:, 1]
    out["z"] = positions[:, 2]
    out["r"] = colors_u8[:, 0]
    out["g"] = colors_u8[:, 1]
    out["b"] = colors_u8[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {vertex_count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with open(cache_path, "wb") as f:
        f.write(header.encode("ascii"))
        out.tofile(f)

    elapsed = time.time() - t0
    mb = cache_path.stat().st_size / 1024 / 1024
    print(f"Done: {mb:.1f} MB, {elapsed:.1f}s")
    return cache_path


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/model.ply")
async def get_model():
    path = app.state.serve_path
    if path and path.exists():
        return FileResponse(str(path), media_type="application/octet-stream")
    return JSONResponse({"error": "No PLY file loaded"}, status_code=404)


@app.get("/model_raw.ply")
async def get_raw_model():
    path = app.state.original_path
    if path and path.exists():
        return FileResponse(str(path), media_type="application/octet-stream")
    return JSONResponse({"error": "No raw PLY"}, status_code=404)


@app.get("/model/info")
async def get_model_info():
    return {
        "is_gsplat": app.state.is_gsplat,
        "current_scene": app.state.current_scene_path,
    }


@app.get("/scenes")
async def list_scenes():
    return {"scenes": app.state.scene_list}


@app.get("/preview")
async def get_preview(path: str):
    """Serve the official preview image for a scene."""
    descs = load_descriptions()
    desc = descs.get(path, {})
    preview_path = desc.get("preview")
    if preview_path and Path(preview_path).exists():
        return FileResponse(preview_path, media_type="image/jpeg")
    return JSONResponse({"error": "No preview available"}, status_code=404)


@app.post("/load_scene")
async def load_scene(request: Request):
    data = await request.json()
    ply_path = Path(data["path"]).resolve()
    if not ply_path.exists() or not str(ply_path).endswith(".ply"):
        return JSONResponse({"error": f"Invalid PLY: {ply_path}"}, status_code=400)
    allowed = any(
        str(ply_path).startswith(str(Path(s["path"]).resolve().parent))
        for s in app.state.scene_list
    ) or str(ply_path) == str(app.state.original_path.resolve())
    if not allowed:
        return JSONResponse({"error": "Path not in scene dirs"}, status_code=403)
    try:
        load_scene_backend(ply_path)
        return {"status": "ok", "is_gsplat": app.state.is_gsplat, "scene": str(ply_path)}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/load_camera")
async def load_camera(request: Request):
    """Read a camera.json from server filesystem and return its contents."""
    data = await request.json()
    cam_path = Path(data["path"]).resolve()
    if not cam_path.exists():
        return JSONResponse({"error": f"File not found: {cam_path}"}, status_code=404)
    try:
        with open(cam_path) as f:
            cam_data = json.load(f)
        return {"status": "ok", "camera": cam_data}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/render")
async def render_gsplat(request: Request):
    renderer = app.state.gsplat_renderer
    if renderer is None:
        return JSONResponse({"error": "3DGS renderer not available"}, status_code=400)

    data = await request.json()
    cam_pos = np.array(data["position"], dtype=np.float64)
    cam_quat = np.array(data["quaternion"], dtype=np.float64)
    fov = float(data["fov"])
    w = int(data.get("width", 1280))
    h = int(data.get("height", 720))

    img = renderer.render(cam_pos, cam_quat, fov, w, h)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/save_render")
async def save_render(request: Request):
    renderer = app.state.gsplat_renderer
    data = await request.json()

    save_dir = Path(data["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    cam_pos = np.array(data["position"], dtype=np.float64)
    cam_quat = np.array(data["quaternion"], dtype=np.float64)
    fov = float(data["fov"])
    w = int(data.get("width", 1920))
    h = int(data.get("height", 1080))

    camera_json = {
        "position": data["position"],
        "quaternion_wxyz": data["quaternion"],
        "fov": fov,
        "width": w,
        "height": h,
    }
    if "camera_info" in data:
        camera_json.update(data["camera_info"])

    cam_path = save_dir / "camera.json"
    with open(cam_path, "w") as f:
        json.dump(camera_json, f, indent=2)

    if renderer is None:
        return JSONResponse({
            "status": "partial",
            "message": "Camera saved, but no GPU renderer available for image",
            "camera_path": str(cam_path),
        })

    img = renderer.render(cam_pos, cam_quat, fov, w, h)
    img_path = save_dir / "first_frame.png"
    img.save(str(img_path))

    return JSONResponse({
        "status": "ok",
        "image_path": str(img_path),
        "camera_path": str(cam_path),
    })


@app.post("/save_render_batch")
async def save_render_batch(request: Request):
    renderer = app.state.gsplat_renderer
    data = await request.json()

    save_dir = Path(data["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    frames = data["frames"]
    w = int(data.get("width", 1920))
    h = int(data.get("height", 1080))

    rendered_count = 0
    all_cameras = []

    for i, frame in enumerate(frames):
        cam_pos = np.array(frame["position"], dtype=np.float64)
        cam_quat = np.array(frame["quaternion"], dtype=np.float64)
        fov = float(frame["fov"])

        camera_entry = {
            "frame_index": i,
            "position": frame["position"],
            "quaternion_wxyz": frame["quaternion"],
            "fov": fov,
            "width": w,
            "height": h,
        }
        all_cameras.append(camera_entry)

        if renderer is not None:
            img = renderer.render(cam_pos, cam_quat, fov, w, h)
            img_path = save_dir / f"gt_{i}.png"
            img.save(str(img_path))
            rendered_count += 1

    cameras_path = save_dir / "cameras.json"
    with open(cameras_path, "w") as f:
        json.dump(all_cameras, f, indent=2)

    if renderer is None:
        return JSONResponse({
            "status": "partial",
            "message": f"Cameras saved ({len(frames)} frames), but no GPU renderer for images",
            "cameras_path": str(cameras_path),
            "rendered_count": 0,
        })

    return JSONResponse({
        "status": "ok",
        "rendered_count": rendered_count,
        "cameras_path": str(cameras_path),
        "save_dir": str(save_dir),
    })


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def main():
    parser = argparse.ArgumentParser(description="PLY 3D Viewer")
    parser.add_argument("--ply", required=True, help="Path to .ply file (initial scene)")
    parser.add_argument("--scene-dir", action="append", default=[], help="Directories to scan for PLY scenes (can be specified multiple times)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--gpu", action="store_true", help="Use gsplat GPU renderer (requires gsplat_rocm env)")
    parser.add_argument("--gpu-device", default="cuda:0", help="GPU device for gsplat (default: cuda:0)")
    args = parser.parse_args()

    ply_path = Path(args.ply).resolve()
    if not ply_path.exists():
        print(f"Error: {ply_path} not found")
        sys.exit(1)

    app.state.use_gpu = args.gpu
    app.state.gpu_device = args.gpu_device
    app.state.gsplat_renderer = None
    app.state.current_scene_path = str(ply_path)

    scene_dirs = [Path(d).resolve() for d in args.scene_dir]
    if ply_path.parent not in scene_dirs:
        scene_dirs.append(ply_path.parent)
    app.state.scene_list = scan_scenes(scene_dirs)
    print(f"Found {len(app.state.scene_list)} PLY scenes in {len(scene_dirs)} dirs")

    size_mb = ply_path.stat().st_size / 1024 / 1024
    print(f"Initial PLY: {ply_path} ({size_mb:.1f} MB)")

    gsplat_flag = is_gsplat_ply(ply_path)
    app.state.original_path = ply_path
    app.state.is_gsplat = gsplat_flag

    if gsplat_flag:
        if args.gpu:
            print("Detected 3DGS format, initializing GPU renderer...")
            from gsplat_render_gpu import GSplatRendererGPU
            app.state.gsplat_renderer = GSplatRendererGPU(ply_path, device=args.gpu_device)
        else:
            print("Detected 3DGS format, initializing CPU renderer...")
            from gsplat_render import GSplatRenderer
            app.state.gsplat_renderer = GSplatRenderer(ply_path)

    app.state.serve_path = detect_and_preprocess(ply_path)

    serve_mb = app.state.serve_path.stat().st_size / 1024 / 1024
    print(f"Serving: {app.state.serve_path} ({serve_mb:.1f} MB)")
    print(f"Open http://127.0.0.1:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
