import ctypes
import time
import numpy as np
from PIL import Image
from pathlib import Path

_lib = None
_lib_dir = Path(__file__).parent

def _load_rasterizer():
    global _lib
    so_path = _lib_dir / "rasterize.so"
    if not so_path.exists():
        import subprocess
        c_path = _lib_dir / "rasterize.c"
        subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", "-o", str(so_path), str(c_path), "-lm"])
    _lib = ctypes.CDLL(str(so_path))
    _lib.rasterize.restype = None
    _lib.rasterize.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]

try:
    _load_rasterizer()
    print("C rasterizer loaded")
except Exception as e:
    print(f"C rasterizer unavailable ({e}), using Python fallback")
    _lib = None


class GSplatRenderer:
    def __init__(self, ply_path: Path):
        t0 = time.time()

        with open(ply_path, "rb") as f:
            properties = []
            vertex_count = 0
            while True:
                line = f.readline().decode("ascii", errors="replace").strip()
                if line == "end_header":
                    break
                if line.startswith("element vertex"):
                    vertex_count = int(line.split()[-1])
                elif line.startswith("property ") and not line.startswith("property list"):
                    properties.append(line.split()[2])

            raw = f.read(vertex_count * len(properties) * 4)

        data = np.frombuffer(raw, dtype="<f4").reshape(vertex_count, len(properties))
        idx = {name: i for i, name in enumerate(properties)}

        self.positions = data[:, [idx["x"], idx["y"], idx["z"]]].copy()

        C0 = 0.28209479177387814
        f_dc = data[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]]
        self.colors = np.clip(f_dc * C0 + 0.5, 0, 1).astype(np.float32)

        raw_opacity = data[:, idx["opacity"]]
        self.opacities = (1.0 / (1.0 + np.exp(-np.clip(raw_opacity, -20, 20)))).astype(np.float32)

        raw_scale = data[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]]
        scales = np.exp(np.clip(raw_scale, -10, 10)).astype(np.float32)

        quats = data[:, [idx["rot_0"], idx["rot_1"], idx["rot_2"], idx["rot_3"]]].copy()
        norms = np.linalg.norm(quats, axis=1, keepdims=True)
        quats /= np.maximum(norms, 1e-8)

        mask = self.opacities > 0.02
        self.positions = self.positions[mask]
        self.colors = np.ascontiguousarray(self.colors[mask])
        self.opacities = np.ascontiguousarray(self.opacities[mask])
        scales = scales[mask]
        quats = quats[mask]
        self.n = len(self.positions)

        self._build_covariances(quats, scales)
        print(f"GSplatRenderer: {self.n:,} gaussians loaded in {time.time()-t0:.1f}s")

    def _build_covariances(self, quats, scales):
        w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
        r00 = 1 - 2 * (y * y + z * z)
        r01 = 2 * (x * y - w * z)
        r02 = 2 * (x * z + w * y)
        r10 = 2 * (x * y + w * z)
        r11 = 1 - 2 * (x * x + z * z)
        r12 = 2 * (y * z - w * x)
        r20 = 2 * (x * z - w * y)
        r21 = 2 * (y * z + w * x)
        r22 = 1 - 2 * (x * x + y * y)

        sx2, sy2, sz2 = scales[:, 0] ** 2, scales[:, 1] ** 2, scales[:, 2] ** 2
        self.cov3d = np.zeros((self.n, 6), dtype=np.float32)
        self.cov3d[:, 0] = r00 * r00 * sx2 + r01 * r01 * sy2 + r02 * r02 * sz2
        self.cov3d[:, 1] = r00 * r10 * sx2 + r01 * r11 * sy2 + r02 * r12 * sz2
        self.cov3d[:, 2] = r00 * r20 * sx2 + r01 * r21 * sy2 + r02 * r22 * sz2
        self.cov3d[:, 3] = r10 * r10 * sx2 + r11 * r11 * sy2 + r12 * r12 * sz2
        self.cov3d[:, 4] = r10 * r20 * sx2 + r11 * r21 * sy2 + r12 * r22 * sz2
        self.cov3d[:, 5] = r20 * r20 * sx2 + r21 * r21 * sy2 + r22 * r22 * sz2

    def render(self, cam_pos, cam_quat_wxyz, fov_deg, width, height):
        t0 = time.time()
        fov = np.deg2rad(fov_deg)
        fy = height / (2 * np.tan(fov / 2))
        fx = fy

        qw, qx, qy, qz = cam_quat_wxyz
        right = np.array([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)])
        up = np.array([2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx)])
        backward = np.array([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)])
        R = np.array([right, up, backward])

        pos_cam = (self.positions - cam_pos[None, :]) @ R.T
        depth = -pos_cam[:, 2]

        px = fx * pos_cam[:, 0] / depth + width / 2
        py = -fy * pos_cam[:, 1] / depth + height / 2

        margin = 200
        visible = (depth > 0.1) & (px > -margin) & (px < width + margin) & (py > -margin) & (py < height + margin)
        vis_idx = np.where(visible)[0]
        n_vis = len(vis_idx)
        print(f"  Visible: {n_vis:,}/{self.n:,}")

        sort_order = np.argsort(-depth[vis_idx])

        c = self.cov3d[vis_idx]
        s3 = np.zeros((n_vis, 3, 3), dtype=np.float32)
        s3[:, 0, 0] = c[:, 0]; s3[:, 0, 1] = s3[:, 1, 0] = c[:, 1]
        s3[:, 0, 2] = s3[:, 2, 0] = c[:, 2]; s3[:, 1, 1] = c[:, 3]
        s3[:, 1, 2] = s3[:, 2, 1] = c[:, 4]; s3[:, 2, 2] = c[:, 5]
        sc = np.einsum("ij,njk,lk->nil", R, s3, R)

        z_v = depth[vis_idx]
        x_v = pos_cam[vis_idx, 0]
        y_v = pos_cam[vis_idx, 1]
        j00 = fx / z_v
        j02 = fx * x_v / (z_v * z_v)
        j11 = -fy / z_v
        j12 = -fy * y_v / (z_v * z_v)

        t0r = j00[:, None] * sc[:, 0, :] + j02[:, None] * sc[:, 2, :]
        t1r = j11[:, None] * sc[:, 1, :] + j12[:, None] * sc[:, 2, :]
        s00 = t0r[:, 0] * j00 + t0r[:, 2] * j02 + 0.3
        s01 = t0r[:, 1] * j11 + t0r[:, 2] * j12
        s11 = t1r[:, 1] * j11 + t1r[:, 2] * j12 + 0.3

        det = np.maximum(s00 * s11 - s01 * s01, 1e-6)
        inv00 = s11 / det
        inv01 = -s01 / det
        inv11 = s00 / det

        trace = s00 + s11
        disc = np.sqrt(np.maximum((s00 - s11) ** 2 / 4 + s01 ** 2, 0))
        lam = trace / 2 + disc
        radius = np.clip(np.ceil(3 * np.sqrt(np.maximum(lam, 0))).astype(np.int32), 0, 256)

        px_v = np.ascontiguousarray(px[vis_idx].astype(np.float32))
        py_v = np.ascontiguousarray(py[vis_idx].astype(np.float32))

        bg = np.array([232, 232, 232], dtype=np.float32) / 255
        img = np.tile(bg, (height, width, 1)).astype(np.float32)

        sort_order_c = np.ascontiguousarray(sort_order.astype(np.int32))
        vis_idx_c = np.ascontiguousarray(vis_idx.astype(np.int32))
        inv00_c = np.ascontiguousarray(inv00.astype(np.float32))
        inv01_c = np.ascontiguousarray(inv01.astype(np.float32))
        inv11_c = np.ascontiguousarray(inv11.astype(np.float32))
        radius_c = np.ascontiguousarray(radius)

        print(f"  Rasterizing ({n_vis:,} splats, {'C' if _lib else 'Python'})...")
        t1 = time.time()

        if _lib is not None:
            count_out = ctypes.c_int(0)
            _lib.rasterize(
                img.ctypes.data, width, height, n_vis,
                sort_order_c.ctypes.data, vis_idx_c.ctypes.data,
                px_v.ctypes.data, py_v.ctypes.data, radius_c.ctypes.data,
                inv00_c.ctypes.data, inv01_c.ctypes.data, inv11_c.ctypes.data,
                self.opacities.ctypes.data, self.colors.ctypes.data,
                ctypes.byref(count_out),
            )
            count = count_out.value
        else:
            count = self._rasterize_python(
                img, width, height, sort_order, vis_idx,
                px[vis_idx], py[vis_idx], radius, inv00, inv01, inv11,
            )

        print(f"  Done: {count:,} splats, raster {time.time()-t1:.1f}s, total {time.time()-t0:.1f}s")
        return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))

    def _rasterize_python(self, img, width, height, sort_order, vis_idx, px_v, py_v, radius, inv00, inv01, inv11):
        count = 0
        for si in range(len(sort_order)):
            vi = sort_order[si]
            gi = vis_idx[vi]
            cx, cy = float(px_v[vi]), float(py_v[vi])
            r = int(radius[vi])
            if r < 1:
                ipx, ipy = int(round(cx)), int(round(cy))
                if 0 <= ipx < width and 0 <= ipy < height:
                    a = float(self.opacities[gi])
                    img[ipy, ipx] = a * self.colors[gi] + (1 - a) * img[ipy, ipx]
                    count += 1
                continue

            x0 = max(0, int(cx) - r)
            y0 = max(0, int(cy) - r)
            x1 = min(width, int(cx) + r + 1)
            y1 = min(height, int(cy) + r + 1)
            if x0 >= x1 or y0 >= y1:
                continue

            xx = np.arange(x0, x1, dtype=np.float32) - cx
            yy = np.arange(y0, y1, dtype=np.float32) - cy
            dx, dy = np.meshgrid(xx, yy)
            power = -0.5 * (inv00[vi] * dx * dx + 2 * inv01[vi] * dx * dy + inv11[vi] * dy * dy)
            weight = np.exp(np.clip(power, -10, 0))
            alpha = float(self.opacities[gi]) * weight
            np.minimum(alpha, 0.99, out=alpha)
            a3 = alpha[:, :, None]
            img[y0:y1, x0:x1] = a3 * self.colors[gi] + (1 - a3) * img[y0:y1, x0:x1]
            count += 1
        return count
