# AMD MI308X 上的 3DGS GPU 渲染 — 简报

> 2026-06-06 ~ 06-08 | PhyBench 3D一致性评估基础设施

## 一句话

在 AMD Instinct MI308X (gfx942) 上编译部署了 gsplat 1.5.3 ROCm，实现 3D Gaussian Splatting 的 GPU 实时渲染，相比纯 Python 基线提速 **~700x**。

## 核心指标

| 渲染方式 | 1920×1080 耗时 | 相对提速 |
|----------|---------------|---------|
| Python baseline | ~120s | 1x |
| C rasterizer (CPU) | ~7s | 17x |
| **gsplat GPU (MI308X)** | **~0.17s** | **~700x** |

## 技术栈

```
gsplat 1.5.3 (AMD PR #957, HPC-Ken)
  ↕ HIP kernels (arch/instinct, CDNA)
PyTorch 2.10.0+rocm7.2.0
  ↕ ROCm 7.2 / HIP
AMD Instinct MI308X (gfx942)
```

## 关键成果

1. **一键安装脚本** `install_gsplat_rocm.sh` — 5步从零构建环境
2. **3D Viewer** — FastAPI + Three.js + gsplat GPU 后端，支持 34 个场景浏览、相机摆放、批量渲染
3. **多数据集集成** — ARKitScenes (18 indoor) + HoliCity (6 street) + DL3DV-10K (8 outdoor) + 官方 POI 描述

## 一个编译坑

`mcmc_perturb_positions` 在 ROCm instinct 端未实现 → 需在 `gsplat/cuda/ext.cpp` 加 `!defined(USE_ROCM)` 条件编译。注意改 cuda/ 不是 hip/，因为 torch hipify 会从 cuda/ 重新生成。
