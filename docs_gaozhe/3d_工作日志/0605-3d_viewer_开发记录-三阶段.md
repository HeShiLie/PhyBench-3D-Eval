# 历史参考文献

docs_gaozhe/3d_工作日志/0605-3d_viewer_开发记录-二阶段.md
docs_gaozhe/3d_工作日志/0605-3d_viewer_开发记录.md

---

# 目标/交付物

增添新功能：
- 标定起始点按钮
- 标定终止点按钮
- 我输入要渲染多少帧 N
- 按下新增的"Screenshot all" 按钮：
    - 起始点 和 终止点连线上，额外均匀sample  N-2 frames，和起始点、终止点处的帧一道，按1080p去渲染
    - 命名按 gt_0 gt_1 ... gt_N
    - 此外，Screenshot all要保留Screenshot中首帧中其他的保留逻辑（如cam pose等）

---

# 实现方案

## 整体思路

在起始点和终止点之间做相机插值：
- **位置**：线性插值（LERP）
- **朝向**：球面线性插值（SLERP，通过 Three.js 的 `Quaternion.slerpQuaternions`）
- **FOV**：线性插值

N 帧均匀分布：`t = i / (N-1)`，其中 `i = 0, 1, ..., N-1`。第 0 帧 = 起始点，第 N-1 帧 = 终止点。

## 1. 前端 UI（`static/index.html`）

Actions 和 Remote Save 之间新增 "Multi-frame Capture" 面板：

```html
<div class="section">
    <h3>Multi-frame Capture</h3>
    <div class="btn-row">
        <button id="btn-mark-start">Mark Start</button>
        <button id="btn-mark-end">Mark End</button>
    </div>
    <div id="mark-status">Start: — | End: —</div>
    <label>Frames (N)</label>
    <input type="number" id="input-num-frames" min="2" max="999" value="10">
    <button id="btn-screenshot-all">Screenshot All</button>
</div>
```

## 2. 前端逻辑（`static/main.js`）

### 状态存储

```js
let startPose = null;  // { position: Vector3, quaternion: Quaternion, fov: number }
let endPose = null;
```

Mark Start / Mark End 按钮点击时，clone 当前相机的 position、camQuat、fov。

### 插值 & 请求

Screenshot All 按钮点击时：
1. 校验 startPose / endPose 已标定、saveDir 非空、N ≥ 2
2. 构造 N 帧数组：

```js
for (let i = 0; i < N; i++) {
    const t = i / (N - 1);
    const pos = new THREE.Vector3().lerpVectors(startPose.position, endPose.position, t);
    const quat = new THREE.Quaternion().slerpQuaternions(startPose.quaternion, endPose.quaternion, t);
    const fov = startPose.fov + (endPose.fov - startPose.fov) * t;
    frames.push({ position: [...], quaternion: [w,x,y,z], fov });
}
```

3. POST 到 `/save_render_batch`，payload：

```json
{
    "save_dir": "/path/to/save",
    "frames": [{ "position": [...], "quaternion": [w,x,y,z], "fov": 60 }, ...],
    "width": 1920,
    "height": 1080
}
```

保存路径复用 Remote Save 面板的 "Server Path" 输入框。

## 3. 后端接口（`app.py`）

新增 `POST /save_render_batch`：

```python
@app.post("/save_render_batch")
async def save_render_batch(request: Request):
    # 1. 解析 save_dir, frames[], width, height
    # 2. mkdir -p save_dir
    # 3. 遍历每一帧：
    #    - 调 renderer.render(pos, quat, fov, w, h) → gt_{i}.png
    #    - 收集 camera pose 信息
    # 4. 写 cameras.json（所有帧的位姿汇总）
    # 5. 返回 { status, rendered_count, cameras_path, save_dir }
```

### 输出文件结构

```
save_dir/
├── gt_0.png          # 起始点渲染（1080p）
├── gt_1.png          # 插值帧
├── ...
├── gt_{N-1}.png      # 终止点渲染（1080p）
└── cameras.json      # 所有帧的相机位姿
```

### cameras.json 格式

```json
[
  {
    "frame_index": 0,
    "position": [x, y, z],
    "quaternion_wxyz": [w, x, y, z],
    "fov": 60,
    "width": 1920,
    "height": 1080
  },
  ...
]
```

### 无 GPU renderer 时

仅保存 `cameras.json`，返回 `status: "partial"`，`rendered_count: 0`。

---

## 文件变更汇总

| 文件 | 变更 |
|------|------|
| `static/index.html` | 新增 "Multi-frame Capture" 面板（Mark Start/End、N 输入、Screenshot All 按钮） |
| `static/main.js` | 新增 startPose/endPose 状态、Mark 按钮事件、SLERP/LERP 插值、Screenshot All 请求逻辑 |
| `app.py` | 新增 `POST /save_render_batch` 接口，批量渲染 + 保存 |