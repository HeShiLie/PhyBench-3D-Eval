# gsplat ROCm GPU 加速落地 (2026-06-06)

## 结果

**gsplat 1.5.3 + ROCm Instinct 在 MI308X 上编译成功，GPU 渲染已集成到 3D Viewer。**

| 渲染方式 | 分辨率 | 3M 高斯耗时 | 提速倍数 |
|----------|--------|-------------|----------|
| 纯 Python (旧) | 1920×1080 | ~120s | 1x |
| C rasterizer (CPU) | 1920×1080 | ~7s | 17x |
| **gsplat GPU (MI308X)** | **1280×720** | **0.17s** | **~700x** |
| gsplat GPU (cold start) | 640×480 | 0.36s | - |

## 安装过程

### 1. 环境克隆

```bash
# conda create --clone 因包缓存损坏失败，改用 cp
sudo cp -a /opt/conda/envs/python3.10 /opt/conda/envs/gsplat_rocm
```

环境基础：torch 2.10.0+rocm7.2.0, Python 3.10, gfx942

### 2. gsplat 源码获取

官方 gsplat v1.5.3 无 ROCm release，使用 AMD 官方提交的 PR #957 分支（HPC-Ken/gsplat）：

```bash
# git clone 因网络问题失败，改用 GitHub API tarball
curl -L -o /tmp/gsplat_rocm.tar.gz \
  "https://api.github.com/repos/HPC-Ken/gsplat/tarball/main"
mkdir -p gsplat_src && tar xzf /tmp/gsplat_rocm.tar.gz -C gsplat_src --strip-components=1

# glm 子模块需要单独拉
curl -L -o /tmp/glm.tar.gz \
  "https://api.github.com/repos/g-truc/glm/tarball/master"
mkdir -p gsplat_src/gsplat/cuda/csrc/third_party/glm
tar xzf /tmp/glm.tar.gz -C gsplat_src/gsplat/cuda/csrc/third_party/glm --strip-components=1
```

### 3. 编译

```bash
cd scripts/3d_viewer/gsplat_src
GSPLAT_BACKEND=rocm_instinct ROCM_HOME=/opt/rocm \
  /opt/conda/envs/gsplat_rocm/bin/python -m pip install --no-build-isolation -e .
```

关键点：
- **必须 `--no-build-isolation`**：否则 pip 会在隔离环境里下载 CUDA 版 torch，导致找 CUDA_HOME 报错
- **必须 `python -m pip`**：`cp -a` 克隆的环境，pip 脚本的 shebang 仍指向原环境
- **GSPLAT_BACKEND=rocm_instinct**：选择 CDNA (gfx942/gfx950) 的 HIP kernel 分支

### 4. 编译修复

`ext.cpp` 中 `mcmc_perturb_positions` 函数在 ROCm instinct 端未实现，编译报错：

```
error: 'mcmc_perturb_positions' is not a member of 'gsplat'
```

修复：在 `gsplat/cuda/ext.cpp` 中加 `!defined(USE_ROCM)` 条件编译跳过：

```cpp
// 原: #if GSPLAT_BUILD_3DGS
// 改: #if GSPLAT_BUILD_3DGS && !defined(USE_ROCM)
```

注意：不能只改 `gsplat/hip/ext.cpp`，因为 torch 的 hipify 会从 `gsplat/cuda/ext.cpp` 重新生成覆盖。

### 5. ROCm PR 状况（截至 2026-06-06）

| PR | 作者 | 状态 | 特点 |
|----|------|------|------|
| #957 | HPC-Ken (AMD) | Open | 独立 HIP kernel，CDNA/RDNA 分别调优 |
| #970 | jeffdaily | Open | PyTorch hipify 自动转换 .cu |
| #955 | - | Closed | 未合并 |

我们使用 #957，因为它有专门的 `arch/instinct/` kernel 分支，直接对准 gfx942。

## 文件变更

```
scripts/3d_viewer/
├── gsplat_render_gpu.py    # 新增：gsplat GPU 渲染器
├── gsplat_src/             # 新增：gsplat 源码（PR #957 分支）
│   ├── gsplat/cuda/ext.cpp # 修改：USE_ROCM 条件编译
│   └── ...
├── app.py                  # 修改：新增 --gpu / --gpu-device 参数
└── static/
    └── index.html          # 修改：默认分辨率改为 1280×720
```

新增环境：`/opt/conda/envs/gsplat_rocm/`

## 启动方式

### GPU 模式（推荐）

```bash
GSPLAT_BACKEND=rocm_instinct ROCR_VISIBLE_DEVICES=7 \
  /opt/conda/envs/gsplat_rocm/bin/python app.py \
  --ply /data/oss_bucket_0/gaozhe.gz/threeD_scenarios/playcanvas.ply \
  --gpu --gpu-device cuda:0 --port 7860
```

- `GSPLAT_BACKEND=rocm_instinct`：选择 CDNA kernel
- `ROCR_VISIBLE_DEVICES=N`：选择 GPU 卡号（AMD 用 ROCR 不是 CUDA_VISIBLE_DEVICES）
- `--gpu`：启用 GPU 渲染
- `--gpu-device cuda:0`：ROCR 限制后的逻辑设备号，固定 cuda:0

### CPU 模式（无需额外环境）

```bash
python app.py \
  --ply /data/oss_bucket_0/gaozhe.gz/threeD_scenarios/playcanvas.ply \
  --port 7860
```

## 内存注意事项

- 3M 高斯加载到 GPU 约需 22GB VRAM
- 1280×720 渲染额外需要 ~5-10GB（tile intersection）
- 1920×1080 需要 ~14GB 额外，总计 ~36GB
- 选择空闲 GPU（`torch.cuda.mem_get_info()` 检查）

## 方案复盘

GPT 的建议是对的：

1. **gsplat ROCm 应排第一优先级** — AMD 官方已有 PR，编译只需修一处
2. **纯 PyTorch 方案 B 确实过于乐观** — alpha 合成的 tile binning + per-pixel 有序 blending 是自定义 kernel 存在的理由
3. **CPU/C renderer 保留作为 baseline** — 无 GPU 环境时仍可用，`--gpu` 不传则自动 fallback
