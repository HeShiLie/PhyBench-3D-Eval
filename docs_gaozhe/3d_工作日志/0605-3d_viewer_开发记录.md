# 3D PLY Viewer 开发记录 (2026-06-05)

## 目标

为 PhyBench 的 3D 场景（3DGS PLY 格式）搭建一个轻量 Web 查看器，用于：
- 自由飞行浏览点云场景
- 精确摆放相机位置/朝向
- 导出高质量 3DGS 渲染截图（用于评估 trigger 设计）

## 架构

```
浏览器 (Three.js 点云)          服务端 (FastAPI + numpy)
┌─────────────────────┐        ┌──────────────────────┐
│  43MB 标准 PLY 点云  │◄───────│  430MB 3DGS PLY 预处理│
│  WASD+IJKL 实时导航  │        │  (SH DC→RGB, 缓存)   │
│                     │ POST   │                      │
│  Screenshot 按钮 ────┼───────►│  GSplatRenderer      │
│                     │ PNG    │  (3DGS 光栅化)        │
│  ◄──────────────────┼────────│                      │
└─────────────────────┘        └──────────────────────┘
```

- 导航用点云（轻量、秒开）
- 截图走服务端 3DGS 渲染（无孔洞、高质量）
- 两者共享相机参数，点 Screenshot 时把 position + quaternion POST 给服务端

## 文件结构

```
scripts/3d_viewer/
├── app.py              # FastAPI 服务端
├── gsplat_render.py    # 服务端 3DGS CPU/C 渲染器
├── rasterize.c         # C 光栅化加速（ctypes 调用）
├── rasterize.so        # 编译产物
├── requirements.txt    # fastapi, uvicorn, numpy
└── static/
    ├── index.html      # 入口页（含 Nebula Notebook 代理兼容）
    ├── main.js         # Three.js 点云查看器 + 相机控制
    └── style.css       # 暗色面板 UI
```

## 相机控制

| 按键 | 功能 |
|------|------|
| W/S | 前进/后退 |
| A/D | 左/右平移 |
| Q/E | 下降/上升 |
| I/K | 俯仰（Pitch）上/下 |
| J/L | 偏航（Yaw）左/右 |
| U/O | 翻滚（Roll）逆时针/顺时针 |
| Shift | 3x 加速 |
| R | 重置相机 |
| F | 朝场景中心对焦 |

所有旋转基于**相机本地坐标系**（quaternion 增量旋转），不是世界坐标。

## 关键技术点

### 3DGS PLY → 标准点云 PLY 预处理
- 原始 PLY 是 3DGS 格式（含 f_dc、opacity、scale、rot 等属性），430MB
- 预处理：提取 position + SH DC 颜色（`color = clip(f_dc * C0 + 0.5, 0, 1)`），输出 43MB 标准 PLY
- 缓存为 `.viewer_cache.ply`，mtime 校验

### 点云渲染优化
- `sizeAttenuation: true` 导致近距离点太大
- 解法：Three.js `onBeforeCompile` 注入 `gl_PointSize = clamp(gl_PointSize, 1.0, uMaxPx)` 限制屏幕空间最大像素

### 相机四元数
- 不用 Euler 角（万向锁 + 世界轴旋转不直觉）
- `camQuat` 维护相机朝向，每帧 `camQuat.multiply(deltaQ)` 做本地轴增量旋转
- `camera.quaternion.copy(camQuat)` 同步到 Three.js

### 服务端 3DGS 渲染
- 加载所有高斯参数（position, color, opacity, 3D covariance）
- 渲染流程：世界→相机变换 → 投影 → 2D 协方差（Jacobian）→ 深度排序 → alpha 合成
- **深度符号**：Three.js 相机看向 -Z，`depth = -pos_cam[:, 2]`（正值表示前方）
- C 光栅化加速（`rasterize.c` → `rasterize.so`，ctypes 调用），比纯 Python 快 ~50-100x

### Nebula Notebook 代理兼容
- 所有 URL 加 `BASE` 前缀：`const BASE = location.pathname.replace(/\/$/, '')`
- `<base>` 标签自动检测路径
- **share=True 禁用**

## 已知问题 & 待优化

### 渲染性能
- C 光栅化器 ~3M 高斯、1920x1080 预计 10-30s（CPU 瓶颈）
- Nebula 代理可能有 60s 超时，大分辨率可能仍然超时
- **需要 GPU 加速方案**（见下方调研）

---

## GPU 加速 3DGS 渲染方案调研

### 机器环境

| 项目 | 值 |
|------|-----|
| GPU | 8x AMD Instinct MI308X (gfx942) |
| VRAM | 192 GB / 卡 |
| ROCm | 7.2.0 |
| hipcc | 7.2，AMD clang 22.0 |
| PyTorch ROCm | `torch280_rocm702` 环境，torch 2.8.0+rocm7.0.2，8 卡可用 |

### 方案对比

#### 方案 A：gsplat (nerfstudio) + ROCm 编译

- **思路**：gsplat 是当前最活跃的 3DGS CUDA 库（nerfstudio 团队维护），社区有 ROCm 适配尝试
- **步骤**：`pip install gsplat` 只有 CUDA wheel；需 clone 源码，hipify CUDA kernel，编译 HIP 版本
- **优点**：性能最好（GPU kernel 级优化，毫秒级渲染）；API 成熟（`gsplat.rasterize()`）
- **风险**：
  - gsplat 的 CUDA kernel 较复杂（tile-based rasterizer, prefix sum, warp-level ops），hipify 不保证一次通过
  - gfx942 (MI300 系列) 是较新架构，部分 warp intrinsics 可能需要适配
  - 编译调试周期不确定
- **工作量**：中-大（1-3 天编译调试）
- **参考**：`github.com/nerfstudio-project/gsplat`

#### 方案 B：纯 PyTorch 标准算子实现（推荐）

- **思路**：用 torch 的 matmul / scatter / gather / sort 等标准算子实现完整 splatting pipeline，不写任何自定义 kernel
- **步骤**：
  1. 预加载所有高斯参数到 GPU tensor
  2. 投影 + 2D 协方差：全部矩阵运算（`torch.einsum`, `torch.matmul`）
  3. 排序：`torch.argsort` by depth
  4. Alpha 合成：tile-based 或 cumsum 近似
- **优点**：
  - 零编译风险，`torch280_rocm702` 环境现成可用
  - 192GB VRAM 完全不是瓶颈
  - 工作量最小
- **难点**：
  - Alpha 合成需要 back-to-front 有序写入，不能完全并行
  - 策略 1：**tile-based** — 图像切 16x16 tile，每个 tile 独立筛选 + 排序 + sequential 合成（torch 循环 tile 数量级 ~几千，可接受）
  - 策略 2：**front-to-back + cumsum** — 用 `torch.cumprod` 算累积透明度 T，final_color = sum(alpha_i * T_i * color_i)，近似一次 scatter 完成。完全并行但精度略低（重叠区域近似）
- **预期速度**：1920x1080，3M 高斯，单卡 MI308X，预计 1-3 秒
- **工作量**：小（半天-1天）

#### 方案 C：diff-gaussian-rasterization hipify

- **思路**：原版 3DGS 论文的官方 CUDA rasterizer（`graphdeco-inria/diff-gaussian-rasterization`），用 `hipify-perl` 转 HIP
- **优点**：渲染质量与原论文一致，性能最优
- **风险**：
  - kernel 非常复杂（cooperative groups, shared memory, warp shuffle）
  - hipify 自动转换覆盖率不高，手动改动多
  - 维护成本高，不值得只为一个离线渲染器做
- **工作量**：大（2-5 天）
- **参考**：`github.com/graphdeco-inria/diff-gaussian-rasterization`

#### 方案 D：Taichi lang

- **思路**：用 Taichi 语言写 gaussian splatting kernel，Taichi 支持 Vulkan 后端理论上可跑 AMD
- **优点**：语法简洁，跨平台
- **风险**：
  - Taichi 的 Vulkan 后端在数据中心 GPU (MI308X) 上的兼容性不确定
  - Taichi 社区活跃度下降
- **工作量**：中
- **参考**：`github.com/wanmeihuali/taichi_3d_gaussian_splatting`

#### 方案 E：HIP C++ 手写 kernel

- **思路**：直接用 hipcc 写光栅化 kernel，通过 ctypes 或 pybind11 调用
- **优点**：完全控制，性能最优，不依赖第三方库
- **风险**：开发量大，需要熟悉 HIP API
- **工作量**：大（3-5 天）

### 修正：方案 B "纯 PyTorch" 过于乐观（2026-06-05 GPT review）

原先推荐方案 B（纯 PyTorch 标准算子，半天搞定 1080p 1-3 秒），**经 GPT 复审认为严重低估了 alpha 合成难度**。

核心问题：3DGS 渲染的真正瓶颈不是投影/协方差/排序（这些确实可以 torch 矩阵运算快速完成），而是 **per-pixel depth-ordered alpha blending**：

- 每个 Gaussian 覆盖多个 pixel，每个 pixel 有一串 Gaussian 需要按深度做 alpha blending
- 这要求 tile binning → per-tile 排序 → per-pixel sequential 合成
- 1080p + 16x16 tile ≈ 8160 个 tile，每个 tile 若对 3M 高斯全扫 ≈ 240 亿次筛选
- Python 级 tile 循环 + 小 tensor kernel launch 开销会吃光性能
- per-pixel ragged list + cumulative transmittance 正是自定义 kernel 存在的理由

**结论：方案 B 可做 preview/fallback，不应作为高质量截图主力。**

### 新发现：AMD 官方已有 GSplat ROCm 文档

- AMD 官方文档：https://rocm.docs.amd.com/projects/gsplat/en/latest/install/gsplat-install.html
- gsplat 1.5.3b2 支持 ROCm 6.4.3 / 7.0.0，推荐 ROCm 7.0.0
- 支持 MI325X、MI300X（gfx942 同族），PyTorch 2.6 / 2.8 ROCm，Python 3.10 / 3.12
- gsplat 仓库有 AMD 提交的 HIP/ROCm 支持 PR：https://github.com/nerfstudio-project/gsplat/pull/957
- **不需要自己 hipify，直接按 AMD 官方流程安装**

我们的环境（MI308X gfx942 + ROCm 7.2 + PyTorch 2.8 ROCm）与官方文档描述非常接近。

### 修正后的推荐路线

| 优先级 | 方案 | 说明 |
|--------|------|------|
| **0** | 保留 CPU/C renderer | 作为 correctness baseline，验证后续 GPU 方案的相机方向/深度/FOV/翻转是否一致 |
| **1** | gsplat ROCm 官方安装 | **最高优先级**。按 AMD 官方文档直装，不自己 hipify。成功则直接替换服务端 renderer |
| **2** | 纯 PyTorch fallback | 只做 720p preview / debug / camera sanity check，不承诺高质量 1080p |
| **3** | WebGL 3DGS viewer | 备选。把 3DGS 放浏览器端渲染，避免服务端 GPU 依赖，但 430MB PLY 需要预处理压缩 |
| **4** | 手写 HIP / hipify | 最后手段，仅当 gsplat 彻底失败且工具非常关键时 |

### 下一步 action items

1. 在 `torch280_rocm702` 环境中尝试安装 gsplat ROCm 版本
2. 验证 `gsplat.rasterization()` 能否在 MI308X 上跑通
3. 如果成功，写一个 `gsplat_render_gpu.py` 替换当前 CPU renderer
4. 保留 `gsplat_render.py`（CPU/C 版）作为 baseline 对照

### 其他设计建议

- **SH 高阶项**：短期只用 DC 即可（摆 camera / 评估 trigger 构图不需要 view-dependent color）。接口预留 `sh_degree=0` 参数
- **默认分辨率**：改为 1280x720（Nebula 代理 60s 超时风险），高质量 1920x1080 可选
- **超时防护**：大分辨率截图可考虑异步任务模式（POST → job_id → 轮询）
