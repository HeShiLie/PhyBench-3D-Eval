# 3D Viewer 二阶段需求 (2026-06-06)

## 需求列表

1. Q/E 升降改为相机局部坐标系（不再是世界 Z 轴绝对升降）
2. 新增"站正"按钮（Stand Upright），消除 roll，对齐世界重力方向
3. 远端保存功能：screenshot 时同时存到服务器指定路径（首帧 1080p + 相机位姿 JSON）

---

## 1. Q/E 相对相机局部升降

**问题**：原来 Q/E 沿世界 Z 轴移动（`camera.position.z += spd`），在相机倾斜时体验不自然——按 E 预期是"头顶方向上升"，实际却是世界坐标的 Z+。

**修改**：`static/main.js` animate() 中，Q/E 改为沿相机局部 up 方向移动，与 WASD 行为一致：

```js
// 旧：
if (keys['e']) camera.position.z += spd;
if (keys['q']) camera.position.z -= spd;

// 新：
const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camQuat);
if (keys['e']) camera.position.addScaledVector(up, spd);
if (keys['q']) camera.position.addScaledVector(up, -spd);
```

## 2. Stand Upright（站正）

**需求**：在 3D 世界探索时相机可能产生 roll（歪头），需要一键"站正"——保持当前朝向但消除 roll，让相机 up 对齐世界重力方向（Z 轴）。

**实现**：

- 快捷键：**G**
- UI 按钮：Actions 区域新增 "Stand Upright"
- 原理：取当前 forward 方向，用 `quatFromDirection(forward, worldUp_Z)` 重建 quaternion，天然消除 roll

```js
function standUpright() {
    const fwd = getForward();
    camQuat.copy(quatFromDirection(fwd, new THREE.Vector3(0, 0, 1)));
    updateCamera();
}
```

**文件变更**：
- `static/main.js`：新增 `standUpright()` 函数，绑定 G 键和按钮事件
- `static/index.html`：Actions 区域新增按钮，Keyboard 表格新增 G 行

## 3. 远端保存（Save to Server）

**需求**：除了前端本地下载 screenshot，还能指定服务器路径，存储：
- `first_frame.png`：1080p GPU 渲染的首帧
- `camera.json`：完整相机位姿（保证能还原场景）

### 前端

`static/index.html` 新增 "Remote Save" 面板：
- 文本输入框：服务器保存路径
- 按钮："Save to Server (1080p)"

`static/main.js` 按钮点击时 POST `/save_render`，payload 包含：
- `save_dir`：服务器保存路径
- `position`、`quaternion`(wxyz)、`fov`：原始相机参数
- `width`/`height`：固定 1920×1080
- `camera_info`：附带 yaw/pitch/roll/lookDirection 等可读信息

### 后端

`app.py` 新增 `POST /save_render` 接口：

```python
@app.post("/save_render")
async def save_render(request: Request):
    # 1. mkdir -p save_dir
    # 2. 写 camera.json（position, quaternion_wxyz, fov, yaw, pitch, roll, lookDirection）
    # 3. 调 GPU renderer 渲染 1080p → save_dir/first_frame.png
    # 4. 返回 {status, image_path, camera_path}
```

**camera.json 格式示例**：

```json
{
  "position": [10.2, -5.3, 3.1],
  "quaternion_wxyz": [0.707, 0.0, 0.0, 0.707],
  "fov": 60,
  "width": 1920,
  "height": 1080,
  "yaw": 45.0,
  "pitch": -10.5,
  "roll": 0.0,
  "lookDirection": [0.707, 0.707, -0.18],
  "up": [0, 0, 1]
}
```

还原时可使用 quaternion_wxyz（精确）或 yaw/pitch/roll（可读），前端 Load Camera JSON 功能已支持后者。

**无 GPU renderer 时**：仅保存 camera.json，返回 `status: "partial"` 提示。

---

## 文件变更汇总

| 文件 | 变更 |
|------|------|
| `static/main.js` | Q/E 局部升降；新增 standUpright()；新增远端保存按钮事件 |
| `static/index.html` | 新增 Stand Upright 按钮 + G 快捷键说明；新增 Remote Save 面板 |
| `app.py` | 新增 `POST /save_render` 接口 |
