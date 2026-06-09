# AMD MI308X 上的 3DGS GPU 渲染 — 详细报告

> 2026-06-06 ~ 06-08 | PhyBench 3D一致性评估基础设施

## 1. 背景与动机

PhyBench 需要用**真实 3D 场景**的渲染帧作为 Ground Truth，评价视频世界模型（World Model）生成帧的 3D 一致性。渲染流程：3DGS 场景 → 指定相机轨迹 → 逐帧 GPU 光栅化 → gt frames。

瓶颈在于：纯 Python 3DGS 渲染一帧 1080p 需要 ~120s，完全不可用。我们的 GPU 是 AMD MI308X，没有 CUDA，需要 ROCm 方案。

```mermaid
graph LR
    A[3DGS PLY 场景] --> B[gsplat GPU 渲染器]
    B --> C[gt frames 1080p]
    C --> D[PhyBench 3D一致性评估]
    
    E[World Model] --> F[pred frames]
    F --> D
    
    style B fill:#1a4b8c,color:#fff
    style D fill:#0f3460,color:#4fc3f7
```

## 2. 技术选型

### 2.1 方案对比

| 方案 | 可行性 | 性能 | 选择 |
|------|--------|------|------|
| gsplat ROCm (PR #957) | AMD 官方提交，CDNA kernel | 亚秒级 | **采用** |
| 纯 PyTorch 手写光栅化 | 理论可行但 tile binning + ordered blending 复杂 | 慢 | 放弃 |
| CPU C rasterizer | 已有 fallback | ~7s/帧 | 保留作 fallback |
| 导出到 Blender/UE | 工具链长，不灵活 | N/A | 未尝试 |

### 2.2 gsplat ROCm PR 现状 (2026-06)

| PR | 作者 | 策略 | 状态 |
|----|------|------|------|
| **#957** | HPC-Ken (AMD) | 独立 HIP kernel, CDNA/RDNA 分别调优 | Open |
| #970 | jeffdaily | PyTorch hipify 自动转换 .cu→.hip | Open |
| #955 | — | — | Closed |

选择 #957：它在 `arch/instinct/` 目录下有专门为 gfx942 优化的 kernel，不依赖 hipify 自动转换的质量。

## 3. 环境与硬件

```
硬件:  AMD Instinct MI308X (gfx942, CDNA 3)
       192GB HBM3, 多 die chiplet 封装
ROCm:  7.2.0
Torch: 2.10.0+rocm7.2.0
gsplat: 1.5.3 (HPC-Ken/gsplat, PR #957 分支)
Python: 3.10
OS:    Linux 5.10.134 (Alibaba Cloud)
```

## 4. 安装过程

```mermaid
flowchart TD
    S1["① 克隆 conda 环境<br/><code>cp -a python3.10 → gsplat_rocm</code>"]
    S2["② 下载 gsplat 源码<br/>HPC-Ken/gsplat PR #957"]
    S3["③ 下载 glm 子模块<br/>g-truc/glm"]
    S4["④ 修复 ext.cpp<br/><code>mcmc_perturb_positions</code> 条件编译"]
    S5["⑤ 编译安装<br/><code>GSPLAT_BACKEND=rocm_instinct pip install -e .</code>"]
    S6["✓ gsplat 1.5.3 可用"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6

    style S4 fill:#8b0000,color:#fff
    style S6 fill:#006400,color:#fff
```

### 4.1 环境克隆

```bash
sudo cp -a /opt/conda/envs/python3.10 /opt/conda/envs/gsplat_rocm
```

> `conda create --clone` 因包缓存损坏失败，`cp -a` 更可靠。副作用：pip shebang 仍指向原环境，后续必须用 `python -m pip`。

### 4.2 源码获取

```bash
# gsplat 主体
curl -L -o /tmp/gsplat_rocm.tar.gz \
  "https://api.github.com/repos/HPC-Ken/gsplat/tarball/main"

# glm 数学库（子模块）
curl -L -o /tmp/glm.tar.gz \
  "https://api.github.com/repos/g-truc/glm/tarball/master"
```

### 4.3 编译修复（关键）

**问题**: `mcmc_perturb_positions` 函数在 ROCm instinct 端未实现，编译报错。

**修复**: 在 `gsplat/cuda/ext.cpp` 中加条件编译：

```cpp
// 原: #if GSPLAT_BUILD_3DGS
// 改: #if GSPLAT_BUILD_3DGS && !defined(USE_ROCM)
```

> **注意**: 必须改 `gsplat/cuda/ext.cpp`，不能只改 `gsplat/hip/ext.cpp`。原因：torch 的 hipify 机制会从 `cuda/` 目录重新生成 `hip/` 目录的文件，覆盖你的修改。

### 4.4 编译命令

```bash
cd gsplat_src
GSPLAT_BACKEND=rocm_instinct ROCM_HOME=/opt/rocm \
  /opt/conda/envs/gsplat_rocm/bin/python -m pip install --no-build-isolation -e .
```

关键参数：

| 参数 | 作用 | 不加的后果 |
|------|------|-----------|
| `--no-build-isolation` | 使用当前环境的 torch | pip 会下载 CUDA 版 torch，找 CUDA_HOME 报错 |
| `python -m pip` | 使用正确的 Python 解释器 | `cp -a` 克隆环境的 pip shebang 指向原环境 |
| `GSPLAT_BACKEND=rocm_instinct` | 选择 CDNA kernel 分支 | 默认走 CUDA 路径，编译失败 |

## 5. 性能实测

### 5.1 渲染性能

场景: PlayCanvas Demo, 2,977,380 个高斯

| 渲染方式 | 分辨率 | 耗时 | 提速 |
|----------|--------|------|------|
| Python baseline (NumPy) | 1920×1080 | ~120s | 1x |
| C rasterizer (CPU, 单线程) | 1920×1080 | ~7s | 17x |
| **gsplat GPU (MI308X)** | **1280×720** | **0.17s** | **~700x** |
| gsplat GPU (MI308X) | 1920×1080 | ~0.4s | ~300x |
| gsplat GPU (cold start) | 640×480 | 0.36s | — |

```mermaid
xychart-beta
    title "渲染耗时对比 (1080p, 对数刻度)"
    x-axis ["Python", "CPU-C", "GPU"]
    y-axis "耗时 (秒, log)" 0.1 --> 200
    bar [120, 7, 0.4]
```

### 5.2 显存占用

| 场景规模 | 加载 VRAM | 渲染额外 (720p) | 渲染额外 (1080p) |
|----------|-----------|----------------|-----------------|
| 800K 高斯 | ~6GB | ~3GB | ~8GB |
| 3M 高斯 | ~22GB | ~8GB | ~14GB |

### 5.3 场景加载性能

| 操作 | 耗时 |
|------|------|
| PLY 解析 + GPU 上传 (3M) | 2.7s |
| PLY 解析 + GPU 上传 (800K) | 0.3s |
| 3DGS→彩色点云转换 (800K, 给 Three.js) | 0.1s |

## 6. 3D Viewer 应用

### 6.1 架构

```mermaid
graph TB
    subgraph Browser
        TJ[Three.js 点云预览] --> |相机参数| API
        UI[控制面板] --> API
    end

    subgraph "FastAPI Server"
        API[REST API]
        API --> GR[gsplat GPU 渲染器]
        API --> SC[场景管理器]
        API --> FS[文件系统 I/O]
    end

    subgraph GPU
        GR --> |HIP kernel| MI[MI308X]
    end

    subgraph Storage
        SC --> PLY[PLY 场景文件]
        SC --> META[scene_descriptions.json]
        FS --> IMG[渲染输出 PNG]
    end

    style MI fill:#1a4b8c,color:#fff
    style GR fill:#0f3460,color:#4fc3f7
```

### 6.2 功能清单

| 功能 | 描述 |
|------|------|
| 场景浏览 | 34 个场景，带官方描述、POI 分类、预览图、来源筛选 |
| WASD 导航 | 第一人称 6DOF 相机控制 |
| GPU 截图 | 服务端 gsplat 渲染 1080p，直接下载 PNG |
| 批量渲染 | Mark Start/End → 插值 N 帧 → 服务端批量渲染 + 保存 |
| 远程保存 | 渲染结果直接写入服务器指定路径 |
| 相机 JSON | 导入/导出/服务器路径加载 |

### 6.3 数据集

| 数据集 | 场景数 | 类型 | 训练步数 | 单场景大小 |
|--------|--------|------|---------|-----------|
| ARKitScenes | 18 | 室内 | 30,000 | 170~360 MB |
| HoliCity | 6 | 伦敦街景 | 9,000 | ~52 MB |
| DL3DV-10K | 8 | 室外多样 | 30,000 | 170~400 MB |
| PlayCanvas | 1 | Demo | — | 432 MB |

### 6.4 启动命令

```bash
ROCR_VISIBLE_DEVICES=0 GSPLAT_BACKEND=rocm_instinct \
  /opt/conda/envs/gsplat_rocm/bin/python scripts/3d_viewer/app.py \
  --ply /data/oss_bucket_0/gaozhe.gz/threeD_scenarios/playcanvas.ply \
  --scene-dir /path/to/arkitscenes \
  --scene-dir /path/to/holicity \
  --scene-dir /path/to/dl3dv \
  --gpu --gpu-device cuda:0 --port 7860
```

## 7. 文件清单

```
scripts/
├── install_envs/
│   └── install_gsplat_rocm.sh       # 一键安装脚本
└── 3d_viewer/
    ├── app.py                        # FastAPI 服务端
    ├── gsplat_render_gpu.py          # gsplat GPU 渲染器封装
    ├── scene_descriptions.json       # 场景元数据 (描述/标签/预览图路径)
    ├── gsplat_src/                   # gsplat 源码 (PR #957)
    └── static/
        ├── index.html                # 前端页面
        ├── main.js                   # Three.js + UI 逻辑
        └── style.css                 # 样式

环境: /opt/conda/envs/gsplat_rocm/
```

## 8. 已知限制

1. **mcmc_perturb_positions 被禁用** — 不影响渲染，但 MCMC 策略下的训练不可用
2. **ROCm PR 未合入主线** — gsplat 官方仍未 merge #957，需持续跟踪
3. **室外场景远景质量** — DL3DV 30K 步训练的场景远景仍有模糊，正在探索一致性编辑补救
4. **显存占用较高** — 3M 高斯 + 1080p 渲染需 ~36GB VRAM

## 9. 后续规划

| 项目 | 优先级 | 状态 |
|------|--------|------|
| 远景一致性编辑 (GPT-Image-2) | P0 | 方案设计中 |
| UE 引擎采集高质量室外场景 | P1 | TBD |
| 保存容器镜像 (gsplat_rocm 环境) | P0 | **待做** |
| 更多 DL3DV 室外场景下载 | P2 | 可按需扩展 |
