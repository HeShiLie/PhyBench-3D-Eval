# ROAM Bench 3D 场景数据下载器需求文档

## 1. 背景

我们正在构建 ROAM Bench 第一版数据集，目标是基于 3D 场景生成可控运镜视频，并用于后续的 WM 视频生成与 3D 一致性评估。

当前选定的 3D 场景来源为：

1. Mip-NeRF 360
2. SceneSplat-7K
3. MatrixCity

第一版不需要下载全量数据，而是需要支持按需下载少量候选场景，用于快速预览、场景筛选、ViPE sanity check 和后续 50 个考题构建。

## 2. 总体目标

实现一个轻量级数据下载与管理工具，支持：

1. 按数据集和场景 ID 下载指定场景。
2. 不默认下载全量数据。
3. 下载后形成统一目录结构。
4. 自动记录每个场景的来源、路径、下载状态、文件大小、备注等信息。
5. 支持 dry-run，先打印将要下载的文件，不实际下载。
6. 支持断点续传或至少避免重复下载。
7. 为后续 Web 端 3DGS 预览和 ViPE sanity check 提供规范输入。

## 3. 第一版需要支持的数据源

### 3.1 Mip-NeRF 360

用途：

* 第一版 sanity set。
* 场景少、质量高、适合快速打通 pipeline。
* 优先选择 garden、bicycle、kitchen、room、bonsai。

候选场景：

```text
garden
bicycle
kitchen
room
bonsai
counter
flowers
stump
treehill
```

第一版默认候选：

```text
garden
bicycle
kitchen
room
bonsai
```

下载策略：

* 不下载全量。
* 支持按场景下载。
* 下载原始图片、相机位姿或官方数据包。
* 如果已有对应 3DGS PLY/checkpoint，也允许通过配置文件指定外部 URL 或本地路径。

### 3.2 SceneSplat-7K

用途：

* 补充室内/室外多样性。
* 直接使用 3DGS PLY 场景，方便 Web 端预览。
* 第一版只抽样下载，不全量下载。

筛选优先级：

```text
Replica 来源
Hypersim 来源
Matterport 来源
ScanNet++ 来源
```

避免优先使用：

```text
普通 ScanNet 低质量扫描
大面积白墙
纯走廊重复纹理
玻璃/镜子很多的场景
家具过密、遮挡过乱的场景
```

下载策略：

* 支持从 HuggingFace 下载指定文件或指定 scene 目录。
* 支持先只拉取 metadata / file list。
* 支持根据配置中的 scene_id 列表下载。
* 不允许默认 clone 或 download 整个 SceneSplat-7K。

### 3.3 MatrixCity

用途：

* Urban split。
* 适合街景、建筑边缘、道路标志、锥桶、箱子、路牌等 marker 设计。
* 第一版只需要 small city / street subset 的少量样本。

下载策略：

* 不下载完整 MatrixCity。
* 优先支持 small city / street view 子集。
* 支持配置 URL 或下载脚本入口。
* 下载后保留图像、相机位姿、深度图或点云等可用文件。
* 如果数据源下载方式复杂，第一版至少实现目录管理和手动下载后的注册功能。

## 4. 目录结构要求

所有数据统一放在一个根目录下，例如：

```text
/data/roam_bench_3d/
├── raw/
│   ├── mipnerf360/
│   │   ├── garden/
│   │   ├── bicycle/
│   │   ├── kitchen/
│   │   ├── room/
│   │   └── bonsai/
│   ├── scenesplat7k/
│   │   ├── <scene_id_001>/
│   │   ├── <scene_id_002>/
│   │   └── <scene_id_003>/
│   └── matrixcity/
│       ├── small_city_street_001/
│       ├── small_city_street_002/
│       └── small_city_street_003/
│
├── processed/
│   ├── previews/
│   ├── gs_ply/
│   └── vipe_sanity/
│
├── manifests/
│   ├── scenes_manifest.json
│   ├── download_manifest.json
│   └── candidates.yaml
│
└── logs/
    ├── download.log
    └── errors.log
```

说明：

* `raw/` 保存原始下载内容。
* `processed/previews/` 后续保存截图、预览视频或 Web viewer 需要的转换文件。
* `processed/gs_ply/` 保存标准化后的 3DGS PLY 或软链接。
* `processed/vipe_sanity/` 保存后续 GT render、ViPE pose 结果等。
* `manifests/` 保存所有场景元信息。
* `logs/` 保存下载日志。

## 5. 配置文件设计

实现一个 YAML 配置文件，例如：

```yaml
root_dir: /data/roam_bench_3d

datasets:
  mipnerf360:
    enabled: true
    scenes:
      - garden
      - bicycle
      - kitchen
      - room
      - bonsai

  scenesplat7k:
    enabled: true
    scenes:
      - scene_id: replica_xxx_001
        source: replica
        hf_path: path/to/scene_or_file
        note: "clean indoor candidate"
      - scene_id: hypersim_xxx_002
        source: hypersim
        hf_path: path/to/scene_or_file
        note: "textured indoor candidate"

  matrixcity:
    enabled: true
    scenes:
      - scene_id: small_city_street_001
        subset: small_city_street
        url: null
        note: "manual registration allowed"
```

要求：

* 配置文件是下载入口。
* 所有要下载的 scene 都在配置文件里声明。
* 如果某个数据源的下载 URL 暂时不确定，允许先把 `url` 或 `hf_path` 留空，但程序需要给出清晰错误提示。
* 支持手动注册已经下载好的本地目录。

## 6. 命令行接口

实现一个 Python CLI，建议文件名：

```text
scripts/download_roam_scenes.py
```

支持以下命令：

### 6.1 查看配置中的候选场景

```bash
python scripts/download_roam_scenes.py list \
  --config configs/roam_scene_download.yaml
```

输出示例：

```text
[Mip-NeRF 360]
- garden
- bicycle
- kitchen
- room
- bonsai

[SceneSplat-7K]
- replica_xxx_001
- hypersim_xxx_002

[MatrixCity]
- small_city_street_001
```

### 6.2 dry-run

```bash
python scripts/download_roam_scenes.py download \
  --config configs/roam_scene_download.yaml \
  --dry-run
```

要求：

* 打印将要下载的数据集、场景、目标路径。
* 不实际下载文件。
* 如果 URL 或 hf_path 缺失，需要提示。

### 6.3 下载全部配置中的候选场景

```bash
python scripts/download_roam_scenes.py download \
  --config configs/roam_scene_download.yaml
```

### 6.4 只下载某个数据集

```bash
python scripts/download_roam_scenes.py download \
  --config configs/roam_scene_download.yaml \
  --dataset mipnerf360
```

### 6.5 只下载某个场景

```bash
python scripts/download_roam_scenes.py download \
  --config configs/roam_scene_download.yaml \
  --dataset mipnerf360 \
  --scene garden
```

### 6.6 注册本地已有数据

```bash
python scripts/download_roam_scenes.py register \
  --dataset matrixcity \
  --scene small_city_street_001 \
  --path /path/to/already/downloaded/matrixcity/small_city_street_001 \
  --config configs/roam_scene_download.yaml
```

注册后需要更新 manifest。

## 7. 下载实现要求

### 7.1 通用要求

* 下载前检查目标路径是否存在。
* 如果目标路径已存在，默认跳过。
* 支持 `--force` 重新下载。
* 支持 `--overwrite` 覆盖已有目录。
* 支持日志记录。
* 下载失败不能中断整个任务，需要记录失败项，并继续下载其他场景。
* 最后输出成功/失败 summary。

### 7.2 HuggingFace 下载支持

SceneSplat-7K 很可能需要 HuggingFace 下载。

要求：

* 优先使用 `huggingface_hub`。
* 支持下载单个文件。
* 支持下载指定目录。
* 支持 repo_id、repo_type、allow_patterns。
* 不允许默认下载整个 repo。

建议接口：

```python
download_hf_scene(
    repo_id: str,
    hf_path: str,
    local_dir: str,
    allow_patterns: list[str] | None = None,
)
```

### 7.3 URL 下载支持

Mip-NeRF 360 / MatrixCity 可能通过普通 URL 下载。

要求：

* 支持 HTTP/HTTPS 下载。
* 大文件下载需要显示进度条。
* 支持断点续传最好；如果暂时不实现，需要避免重复下载。
* 下载后如果是 `.zip` / `.tar` / `.tar.gz`，支持自动解压。
* 解压后保留原始压缩包可配置，默认保留。

### 7.4 手动下载支持

有些数据源可能需要网页申请、登录、手动下载或 license 同意。

要求：

* 对这类数据源，CLI 不应强行失败。
* 支持 `register` 模式把已有目录纳入统一管理。
* manifest 里标记为 `download_mode: manual`。

## 8. Manifest 设计

下载后生成或更新：

```text
manifests/scenes_manifest.json
```

每个场景一条记录：

```json
{
  "scene_uid": "mipnerf360_garden",
  "dataset": "mipnerf360",
  "scene_id": "garden",
  "scene_type": "outdoor_garden",
  "local_path": "/data/roam_bench_3d/raw/mipnerf360/garden",
  "download_status": "success",
  "download_mode": "url",
  "source_url": "xxx",
  "file_size_bytes": 123456789,
  "has_images": true,
  "has_poses": true,
  "has_depth": false,
  "has_ply": false,
  "has_3dgs": false,
  "preview_ready": false,
  "vipe_sanity_status": "not_run",
  "notes": "first batch sanity candidate"
}
```

字段要求：

```text
scene_uid：全局唯一 ID，格式为 <dataset>_<scene_id>
dataset：数据集名称
scene_id：原始场景 ID
scene_type：可选，场景类型
local_path：本地路径
download_status：success / failed / skipped / manual_registered
download_mode：url / huggingface / manual
source_url：来源 URL，可为空
file_size_bytes：本地目录大小
has_images：是否有图像
has_poses：是否有相机位姿
has_depth：是否有深度图
has_ply：是否有 PLY
has_3dgs：是否有 3DGS 文件
preview_ready：是否已经可被 Web viewer 预览
vipe_sanity_status：not_run / passed / failed
notes：备注
```

另外生成：

```text
manifests/download_manifest.json
```

记录每次下载任务：

```json
{
  "timestamp": "2026-06-06Txx:xx:xx",
  "config": "configs/roam_scene_download.yaml",
  "num_total": 10,
  "num_success": 8,
  "num_failed": 1,
  "num_skipped": 1,
  "failed_items": [
    {
      "dataset": "scenesplat7k",
      "scene_id": "xxx",
      "reason": "hf_path missing"
    }
  ]
}
```

## 9. 场景筛选元信息

除了下载，还需要预留字段给人工筛选。

建议在 `candidates.yaml` 中维护：

```yaml
candidates:
  - scene_uid: mipnerf360_garden
    dataset: mipnerf360
    scene_id: garden
    scene_type: outdoor_garden
    texture_score: 5
    geometry_score: 5
    marker_score: 4
    vipe_friendly_score: 5
    download_priority: 1
    selected_for_v1: true
    notes: "good outdoor sanity scene"

  - scene_uid: scenesplat7k_replica_xxx_001
    dataset: scenesplat7k
    scene_id: replica_xxx_001
    scene_type: indoor_room
    texture_score: null
    geometry_score: null
    marker_score: null
    vipe_friendly_score: null
    download_priority: 2
    selected_for_v1: false
    notes: "need web preview"
```

评分说明：

```text
texture_score：纹理丰富度，1-5
geometry_score：几何结构清晰度，1-5
marker_score：是否容易放/追踪 marker，1-5
vipe_friendly_score：是否适合 ViPE pose estimation，1-5
download_priority：下载优先级，1 最高
selected_for_v1：是否进入第一版候选
```

## 10. 第一版默认候选

### 10.1 Mip-NeRF 360

默认加入：

```text
garden
bicycle
kitchen
room
bonsai
```

备选：

```text
counter
flowers
stump
treehill
```

### 10.2 SceneSplat-7K

第一版代码不需要内置具体 scene_id，但需要支持用户在 YAML 中填写。

建议筛选方向：

```text
Replica indoor clean rooms
Hypersim indoor textured scenes
Matterport rooms with rich geometry
ScanNet++ high-quality scans
```

### 10.3 MatrixCity

第一版支持：

```text
small_city_street
small_city_aerial
```

优先：

```text
small_city_street
```

如果无法自动下载，至少支持手动注册本地路径。

## 11. 后续预览接口预留

下载器不需要立刻实现 Web viewer，但目录结构和 manifest 要给后续预览工具使用。

后续预览工具可能包括：

```text
SuperSplat
antimatter15 3DGS viewer
本地 Three.js/FastAPI viewer
自研 3D PLY Viewer
```

因此需要尽量识别并记录：

```text
PLY 文件路径
3DGS 文件路径
images 路径
camera pose 文件路径
depth 路径
```

manifest 可以额外加入：

```json
{
  "main_ply_path": "/path/to/point_cloud.ply",
  "images_dir": "/path/to/images",
  "poses_path": "/path/to/transforms.json",
  "depth_dir": "/path/to/depths"
}
```

## 12. 验收标准

第一版完成后，至少满足：

1. 可以通过 YAML 配置指定 Mip-NeRF 360 的 5 个候选场景。
2. 可以 list / dry-run / download / register。
3. 可以跳过已存在场景，避免重复下载。
4. 可以生成 `scenes_manifest.json`。
5. 可以生成 `download_manifest.json`。
6. SceneSplat-7K 支持 HuggingFace 单文件或单目录下载接口。
7. MatrixCity 支持手动注册，自动下载可以后续补。
8. 下载失败时有清晰日志，不影响其他场景。
9. 目录结构符合 ROAM Bench 后续处理要求。
10. 代码结构清晰，方便后续接 Web 预览和 ViPE sanity check。

## 13. 推荐代码结构

```text
.
├── configs/
│   └── roam_scene_download.yaml
├── scripts/
│   └── download_roam_scenes.py
├── roam_data/
│   ├── __init__.py
│   ├── config.py
│   ├── downloader.py
│   ├── hf_utils.py
│   ├── url_utils.py
│   ├── manifest.py
│   ├── registry.py
│   └── file_utils.py
└── README_roam_download.md
```

模块说明：

```text
config.py：读取和校验 YAML
downloader.py：统一下载逻辑
hf_utils.py：HuggingFace 下载
url_utils.py：普通 URL 下载和解压
manifest.py：manifest 读写
registry.py：手动注册已有数据
file_utils.py：目录大小、文件类型识别、路径工具
```

## 14. 依赖

建议依赖：

```text
pyyaml
tqdm
requests
huggingface_hub
rich
```

可选：

```text
aria2c
```

如果系统有 `aria2c`，可以优先使用它下载大文件；没有则 fallback 到 Python requests。

## 15. 注意事项

1. 不要默认下载任何全量大数据集。
2. 所有下载必须由配置文件显式指定。
3. 对 HuggingFace 数据集必须使用 allow_patterns 或指定路径，避免误拉全量。
4. 对需要 license / 登录的数据，只做提示或 manual register。
5. 第一版重点是工程闭环，不是覆盖全部数据源。
6. manifest 的字段要尽量完整，因为后续 3D preview、trajectory design、ViPE sanity check 都会依赖它。
