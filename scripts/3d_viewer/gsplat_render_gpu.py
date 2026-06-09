import time
import numpy as np
from PIL import Image
from pathlib import Path

import torch

os_env_set = False
def _ensure_env():
    global os_env_set
    if not os_env_set:
        import os
        os.environ.setdefault("GSPLAT_BACKEND", "rocm_instinct")
        os_env_set = True

_ensure_env()
import gsplat


class GSplatRendererGPU:
    def __init__(self, ply_path: Path, device: str = "cuda:0"):
        t0 = time.time()
        self.device = torch.device(device)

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

        positions = data[:, [idx["x"], idx["y"], idx["z"]]]

        C0 = 0.28209479177387814
        f_dc = data[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]]
        colors = np.clip(f_dc * C0 + 0.5, 0, 1).astype(np.float32)

        raw_opacity = data[:, idx["opacity"]]
        opacities_sig = (1.0 / (1.0 + np.exp(-np.clip(raw_opacity, -20, 20)))).astype(np.float32)

        raw_scale = data[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]]

        quats = data[:, [idx["rot_0"], idx["rot_1"], idx["rot_2"], idx["rot_3"]]].copy()
        norms = np.linalg.norm(quats, axis=1, keepdims=True)
        quats /= np.maximum(norms, 1e-8)

        scales = np.exp(np.clip(raw_scale, -10, 10)).astype(np.float32)

        mask = opacities_sig > 0.02
        positions = positions[mask]
        colors = colors[mask]
        opacities_sig = opacities_sig[mask]
        scales = scales[mask]
        quats = quats[mask]
        self.n = len(positions)

        self.means = torch.from_numpy(positions).to(self.device)
        self.colors = torch.from_numpy(colors).to(self.device)
        self.quats = torch.from_numpy(quats).to(self.device)
        self.scales = torch.from_numpy(scales).to(self.device)
        self.opacities = torch.from_numpy(opacities_sig).to(self.device)

        torch.cuda.synchronize(self.device)
        print(f"GSplatRendererGPU: {self.n:,} gaussians loaded to {device} in {time.time()-t0:.1f}s")

    def render(self, cam_pos, cam_quat_wxyz, fov_deg, width, height):
        t0 = time.time()
        device = self.device

        qw, qx, qy, qz = [float(v) for v in cam_quat_wxyz]
        right = [1 - 2*(qy*qy + qz*qz), 2*(qx*qy + qw*qz), 2*(qx*qz - qw*qy)]
        up    = [2*(qx*qy - qw*qz), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz + qw*qx)]
        back  = [2*(qx*qz + qw*qy), 2*(qy*qz - qw*qx), 1 - 2*(qx*qx + qy*qy)]

        # Three.js: right/up/backward → OpenCV: right/down/forward (gsplat expects +Z = in front)
        R = torch.tensor([right, [-v for v in up], [-v for v in back]], dtype=torch.float32)
        t = -R @ torch.tensor(cam_pos, dtype=torch.float32)

        viewmat = torch.eye(4, dtype=torch.float32)
        viewmat[:3, :3] = R
        viewmat[:3, 3] = t
        viewmat = viewmat.unsqueeze(0).to(device)

        fov = np.deg2rad(fov_deg)
        fy = height / (2 * np.tan(fov / 2))
        fx = fy
        cx = width / 2.0
        cy = height / 2.0

        K = torch.tensor([
            [fx, 0., cx],
            [0., fy, cy],
            [0., 0., 1.],
        ], dtype=torch.float32).unsqueeze(0).to(device)

        torch.cuda.synchronize(device)
        t1 = time.time()

        with torch.no_grad():
            render_colors, render_alphas, info = gsplat.rasterization(
                means=self.means,
                quats=self.quats,
                scales=self.scales,
                opacities=self.opacities,
                colors=self.colors,
                viewmats=viewmat,
                Ks=K,
                width=width,
                height=height,
            )

        torch.cuda.synchronize(device)
        t2 = time.time()

        bg = torch.tensor([232/255, 232/255, 232/255], device=device)
        alpha = render_alphas[0]  # (H, W, 1)
        img = render_colors[0] + (1 - alpha) * bg
        img_np = img.clamp(0, 1).cpu().numpy()
        img_uint8 = (img_np * 255).astype(np.uint8)

        print(f"  GPU rasterize: {t2-t1:.2f}s, total: {time.time()-t0:.2f}s")
        return Image.fromarray(img_uint8)
