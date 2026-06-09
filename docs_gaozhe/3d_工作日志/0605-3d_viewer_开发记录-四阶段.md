# 3D Viewer 四阶段：场景切换 + 数据集下载 (2026-06-06)

## 历史参考文献

- docs_gaozhe/3d_工作日志/0605-3d_viewer_开发记录.md（一阶段：基础 viewer + GPU 渲染）
- docs_gaozhe/3d_工作日志/0605-3d_viewer_开发记录-二阶段.md（二阶段：Q/E 局部升降、Stand Upright、远端保存）
- docs_gaozhe/3d_工作日志/0605-3d_viewer_开发记录-三阶段.md（三阶段：Multi-frame Capture 轨迹渲染）

---

## 需求

1. 下载 3D 场景数据集样本到 `/mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/`
2. 3D Viewer 支持**场景切换**——在前端下拉菜单选择不同 PLY 场景，无需重启服务

---

## 1. 数据集下载

### 下载策略

通过 `huggingface-cli download`（走 hf-mirror.com 镜像）按需下载。环境注意事项：
- 必须设置 `HF_HUB_ENABLE_HF_TRANSFER=0`（机器上没有 hf_transfer 包）
- 没有 aria2c，使用默认下载器
- HF Token 在 `/mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/hf_tokens.txt`

### 1.1 Mip-NeRF 360

- **HF Repo**: `nvs-bench/mipnerf360`（dataset）
- **内容**: 9 个场景（garden, bicycle, kitchen, room, bonsai, counter, flowers, stump, treehill）
- **格式**: 原始图片 + COLMAP sparse reconstruction（`sparse/0/cameras.bin`, `images.bin`, `points3D.bin`）
- **注意**: 无 3DGS PLY，需后续训练 3DGS 才能在 Viewer 中预览
- **本地路径**: `/mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/mipnerf360/`

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=0 \
huggingface-cli download nvs-bench/mipnerf360 \
  --repo-type dataset --token <TOKEN> \
  --local-dir /mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/mipnerf360 \
  --max-workers 8
```

### 1.2 ARKitScenes 3DGS（SceneSplat 系列）

- **HF Repo**: `SceneSplatPro/arkitscenes_mcmc_3dgs_new`（dataset，gated）
- **内容**: 1627 个室内场景，每个场景含 3DGS PLY
- **格式**: 每个 scene 目录包含：
  - `ply/point_cloud_30000.ply` — **3DGS PLY（可直接在 Viewer 中查看）**
  - `transforms_train.json` — 训练视图相机位姿
  - `stats/val_step30000.json` — 训练统计
  - `videos/traj_30000.mp4` — 轨迹预览视频
- **Gated Repo**: 需先到 HF 网页接受 license（auto 审批，即时生效）
- **抽样**: 20 个场景
- **本地路径**: `/mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/arkitscenes_mcmc_3dgs/`

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=0 \
huggingface-cli download SceneSplatPro/arkitscenes_mcmc_3dgs_new \
  --repo-type dataset --token <TOKEN> \
  --local-dir /mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/arkitscenes_mcmc_3dgs \
  --include "41048190/*" "41048223/*" "41048225/*" ... \
  --max-workers 8
```

### 1.3 MatrixCity

- **HF Repo**: `BoDai/MatrixCity`（dataset）
- **内容**: 虚拟城市多视角渲染数据
- **格式**: 图片 tar 包 + transforms.json 相机位姿
- **下载范围**: `small_city/` 子集（aerial + street）
- **注意**: 无 3DGS PLY，需后续训练；tar 文件较大（单个 block ~1-2GB）
- **本地路径**: `/mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/MatrixCity/`

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=0 \
huggingface-cli download BoDai/MatrixCity \
  --repo-type dataset --token <TOKEN> \
  --local-dir /mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/MatrixCity \
  --include "small_city/*" "README.md" \
  --max-workers 8
```

### 数据集与 Viewer 兼容性

| 数据集 | 有 3DGS PLY | 可直接 Viewer 查看 | 说明 |
|--------|:-----------:|:------------------:|------|
| ARKitScenes 3DGS | ✓ | ✓ | 室内场景，PLY 直接可用 |
| Mip-NeRF 360 | ✗ | ✗ | 需先训练 3DGS |
| MatrixCity | ✗ | ✗ | 需先训练 3DGS |

---

## 2. 场景切换功能

### 2.1 后端（`app.py`）

#### 新增启动参数

```
--scene-dir DIR [DIR ...]    额外的 PLY 场景扫描目录（可指定多个）
```

`--ply` 所在目录会自动加入扫描列表。

#### 场景扫描函数 `scan_scenes()`

启动时递归扫描 `--scene-dir` 下所有 `*.ply` 文件（跳过 `.viewer_cache.ply` 缓存），构建场景列表。每个场景记录：
- `path`：PLY 文件绝对路径
- `label`：显示名（`目录名/子路径`）
- `size_mb`：文件大小

#### 新增 API

**`GET /scenes`** — 返回场景列表

```json
{
  "scenes": [
    { "path": "/path/to/scene.ply", "label": "arkitscenes/41048190/ply", "size_mb": 232.7 },
    ...
  ]
}
```

**`POST /load_scene`** — 切换到指定场景

请求：
```json
{ "path": "/path/to/scene.ply" }
```

处理流程：
1. 路径安全校验（必须在 scene_list 已知目录下）
2. 释放旧 GPU renderer（`del` + `torch.cuda.empty_cache()`）
3. 检测新 PLY 是否为 3DGS 格式
4. 若 3DGS 且 `--gpu` 模式，重新初始化 `GSplatRendererGPU`（~2-3s）
5. 调用 `detect_and_preprocess()` 生成 Three.js 可用的彩色点云
6. 更新 `app.state.serve_path`、`app.state.is_gsplat`

返回：
```json
{ "status": "ok", "is_gsplat": true, "scene": "/path/to/scene.ply" }
```

**`GET /model/info`** — 扩展，增加 `current_scene` 字段

```json
{ "is_gsplat": true, "current_scene": "/path/to/current.ply" }
```

#### 辅助函数

- `is_gsplat_ply(path)` — 从 `detect_and_preprocess` 中提取出来的 3DGS 格式检测
- `load_scene_backend(path)` — 统一的场景加载逻辑

### 2.2 前端

#### UI（`index.html`）

面板顶部新增 "Scene" 区域：
- `<select id="scene-selector">` — 场景下拉列表
- `<div id="scene-info">` — 场景类型提示（3DGS / Point cloud）
- 仅当场景数 > 1 时显示

#### 逻辑（`main.js`）

**初始化**：页面加载时 `fetch('/scenes')`，填充下拉列表，默认选中当前场景。

**切换流程**（`switchScene(path)`）：
1. 禁用选择器，显示 "Loading scene..."
2. `POST /load_scene` 请求后端切换
3. 清理当前 Three.js 点云对象（`dispose geometry/material`、`scene.remove`）
4. 重新调用 `loadPointCloud()`，URL 带 `?timestamp` cache buster
5. 加载完成后自动 `resetCamera()` + `syncSlidersToState()`
6. 更新 `serverCanRender` 标志

**`loadPointCloud()` 改进**：
- 开头增加旧对象清理逻辑
- URL 加 `?Date.now()` 防止浏览器缓存旧模型
- 加载完成后自动 reset camera 到新场景中心

**新增 `setupSceneHelpers(minZ)`**：根据场景包围盒调整 grid 和 axes 的位置/缩放。

---

## 文件变更汇总

| 文件 | 变更 |
|------|------|
| `app.py` | 新增 `--scene-dir` 参数、`scan_scenes()`、`is_gsplat_ply()`、`load_scene_backend()`；新增 `GET /scenes`、`POST /load_scene`；扩展 `GET /model/info` |
| `static/index.html` | 新增 Scene 选择器面板 |
| `static/main.js` | 新增场景列表加载、`switchScene()`、`setupSceneHelpers()`；改进 `loadPointCloud()` 支持重复调用 |

---

## 使用方式

```bash
# 启动时指定额外场景目录
GSPLAT_BACKEND=rocm_instinct ROCR_VISIBLE_DEVICES=7 \
python app.py \
  --ply /data/oss_bucket_0/gaozhe.gz/threeD_scenarios/playcanvas.ply \
  --scene-dir /mnt/xlab-nas-wm/gaozhe.gz/hf_datasets/arkitscenes_mcmc_3dgs \
  --gpu --gpu-device cuda:0 --port 7860
```

启动后会输出扫描到的场景数量，在浏览器面板顶部可通过下拉菜单切换场景。
