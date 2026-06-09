下面这版可以直接丢给 Claude/Cursor，让它按需求实现。目标是：**在星云 notebook / 远程服务器上启动一个网页前端，加载 `.ply`，用 WASD+IJKL 摆相机，随时截图导出当前视角图片**。

# 需求书：PLY 3D 场景相机摆放与截图工具

## 1. 背景

我有一些 3D `.ply` 文件，可能是点云，也可能是 mesh。我希望在远程 notebook / 服务器环境中加载这些 `.ply` 场景，并通过网页前端交互式摆放相机，最终渲染/截图出一张指定视角的图片。

我的本地设备是 MacBook Air，图形渲染能力有限，因此希望主要运行在远程服务器/星云 notebook 上，然后通过端口转发在本地浏览器访问网页前端。

需要注意：远程机器可能是 AMD GPU，也可能没有可用的桌面图形环境。因此实现时应尽量避免依赖 CUDA 或本地 GUI，优先采用浏览器端 WebGL / Three.js 渲染。

---

## 2. 总体目标

实现一个轻量级 Web 工具：

1. 支持加载 `.ply` 文件。
2. 支持在网页中显示 3D 点云/mesh。
3. 支持用键盘控制相机移动和旋转。
4. 支持实时查看当前相机位置与朝向。
5. 支持一键导出当前视角截图为 PNG。
6. 支持保存/复制当前相机参数，方便复现视角。
7. 能在远程服务器上启动服务，通过端口转发在本地浏览器访问。

---

## 3. 技术路线建议

优先使用：

* 后端：Python + FastAPI 或 Flask
* 前端：Three.js
* PLY 加载：Three.js 的 `PLYLoader`
* 截图：浏览器端 `canvas.toDataURL()` 导出 PNG
* 服务启动：`python app.py --host 0.0.0.0 --port 7860`

尽量不要使用需要服务器端 OpenGL GUI 的方案，例如直接依赖 Open3D 可视化窗口。
Three.js 渲染发生在浏览器端，因此远程服务器不需要强图形环境，适合通过端口转发使用。

---

## 4. 功能需求

### 4.1 文件加载

支持以下两种方式之一，优先实现第一种：

#### 方式 A：命令行指定 PLY 路径

启动时传入 `.ply` 文件路径：

```bash
python app.py --ply /path/to/scene.ply --host 0.0.0.0 --port 7860
```

网页打开后自动加载该 PLY。

#### 方式 B：网页上传 PLY

网页中提供上传按钮，用户选择 `.ply` 文件后加载显示。

如果两者都实现，优先级为：

1. 命令行指定路径
2. 网页上传文件

---

### 4.2 PLY 类型兼容

`.ply` 可能是：

1. 点云：只有 vertices，没有 faces。
2. Mesh：有 vertices 和 faces。
3. 带 RGB 颜色的点云。
4. 不带颜色的点云。
5. 带 vertex color 的 mesh。
6. 不带材质的 mesh。

要求：

* 如果是点云，使用 `THREE.Points` 渲染。
* 如果是 mesh，使用 `THREE.Mesh` 渲染。
* 如果有 vertex color，尽量显示原始颜色。
* 如果没有颜色，使用默认浅灰色或白色。
* 点云需要提供可调节 point size，默认值例如 `0.01` 或根据场景尺度自适应。

---

### 4.3 场景初始化

加载 PLY 后：

1. 自动计算 bounding box。
2. 自动将模型居中。
3. 自动设置初始相机位置，使整个场景可见。
4. 默认背景颜色为浅灰或白色。
5. 添加坐标轴辅助线，可开关。
6. 添加网格地面，可开关。
7. 添加简单光源，mesh 模式下需要能看清几何结构。

推荐初始相机：

* `lookAt = bbox.center`
* `distance = max(bbox.size) * 2.0`
* `camera.position = center + [distance, -distance, distance * 0.6]`
* `up = [0, 0, 1]`

注意：很多 3D 数据是 Z-up，因此默认使用 Z 轴作为上方向。

---

## 5. 相机控制需求

核心需求：支持 WASD + IJKL 控制相机。

### 5.1 控制模式

实现一个自由飞行相机，类似游戏 spectator camera / free camera。

相机状态包括：

* position：相机位置
* yaw：水平朝向角
* pitch：俯仰角
* roll：可选，不强制
* forward/right/up 三个方向向量

---

### 5.2 键盘映射

默认键盘控制如下：

#### 平移控制

| 按键 | 动作          |
| -- | ----------- |
| W  | 相机沿当前视线方向前进 |
| S  | 相机沿当前视线方向后退 |
| A  | 相机沿当前右方向左移  |
| D  | 相机沿当前右方向右移  |
| Q  | 相机沿世界 Z 轴下降 |
| E  | 相机沿世界 Z 轴上升 |

#### 旋转控制

| 按键 | 动作       |
| -- | -------- |
| J  | yaw 左转   |
| L  | yaw 右转   |
| I  | pitch 上仰 |
| K  | pitch 下俯 |

可选：

| 按键 | 动作              |
| -- | --------------- |
| U  | roll 逆时针        |
| O  | roll 顺时针        |
| R  | 重置相机            |
| F  | 相机重新对准模型中心      |
| P  | 打印当前相机参数到界面/控制台 |

---

### 5.3 控制细节

要求：

1. 按住按键时连续移动，而不是只触发一次。
2. 支持多键同时按下，例如 `W + J` 表示边前进边左转。
3. 帧率相关的移动要使用 `deltaTime`，避免不同机器速度不一致。
4. 提供 UI 调节：

   * move speed
   * rotation speed
   * point size
   * FOV
5. 鼠标控制可选，不是必须。但可以保留 OrbitControls 作为辅助模式。

推荐默认参数：

```js
moveSpeed = sceneScale * 0.5;       // 每秒移动距离
rotationSpeed = 60 deg / second;    // 每秒旋转角度
fov = 60;
```

---

## 6. 相机参数显示与保存

网页右侧或左上角显示当前相机参数：

```json
{
  "position": [x, y, z],
  "yaw": yaw,
  "pitch": pitch,
  "fov": fov,
  "lookDirection": [dx, dy, dz],
  "up": [ux, uy, uz]
}
```

提供按钮：

1. `Copy Camera JSON`：复制当前相机参数。
2. `Save Camera JSON`：下载当前相机参数为 `camera.json`。
3. `Load Camera JSON`：从已有 JSON 恢复相机位姿。
4. `Screenshot`：导出当前画面为 PNG。

---

## 7. 截图导出需求

点击 `Screenshot` 后，导出当前 canvas 画面为 PNG。

要求：

1. 默认输出分辨率为当前 canvas 分辨率。
2. 支持设置输出分辨率，例如：

   * 1280 × 720
   * 1920 × 1080
3. 截图文件名包含时间戳，例如：

```text
render_20260605_153012.png
```

4. 截图应该包含当前视角下的模型。
5. UI 面板本身不要出现在截图里，只截 3D canvas。

---

## 8. 前端 UI 需求

页面至少包含：

1. 主 3D 视口。
2. 控制说明面板。
3. 当前相机参数面板。
4. 参数调节区：

   * move speed
   * rotation speed
   * point size
   * FOV
   * background color
   * show axis
   * show grid
5. 操作按钮：

   * Reset Camera
   * Focus Object
   * Copy Camera JSON
   * Save Camera JSON
   * Load Camera JSON
   * Screenshot

页面布局建议：

* 左侧/中央：3D viewport
* 右侧：controls panel
* 或者右上角浮动 panel

---

## 9. 服务端需求

如果使用 FastAPI / Flask：

### 9.1 启动命令

```bash
python app.py --ply /path/to/scene.ply --host 0.0.0.0 --port 7860
```

### 9.2 服务端职责

1. 提供 HTML/JS/CSS 静态页面。
2. 提供 `/model.ply` 接口，返回指定 PLY 文件。
3. 可选：提供上传接口 `/upload`。
4. 不需要在服务端做重型渲染。
5. 不依赖 CUDA。
6. 不依赖服务器 GUI。

---

## 10. 端口转发使用方式

远程服务器上启动：

```bash
python app.py --ply /path/to/scene.ply --host 0.0.0.0 --port 7860
```

本地通过 SSH 端口转发：

```bash
ssh -L 7860:127.0.0.1:7860 user@remote_server
```

然后本地浏览器访问：

```text
http://127.0.0.1:7860
```

如果是 notebook 平台已有端口转发机制，则使用平台提供的访问链接。

---

## 11. 兼容性要求

1. 应能运行在 Linux 远程服务器。
2. 不要求服务器有 NVIDIA GPU。
3. 不要求 CUDA。
4. 不要求桌面环境。
5. 浏览器端需要支持 WebGL。
6. Chrome / Edge / Safari 尽量可用，优先保证 Chrome。
7. 大 PLY 文件可能较慢，但不能直接崩溃；需要在 README 中说明性能限制。

---

## 12. 项目结构建议

```text
ply_camera_viewer/
  app.py
  requirements.txt
  README.md
  static/
    index.html
    main.js
    style.css
  examples/
    camera_example.json
```

---

## 13. requirements.txt

建议包含：

```text
fastapi
uvicorn
python-multipart
```

如果使用 Flask，则：

```text
flask
```

前端 Three.js 可以用 CDN，也可以下载到本地。
为了远程服务器无外网时可用，建议将 Three.js、PLYLoader 等文件放到本地 `static/vendor/` 下。

---

## 14. README 需要包含

README 中请写清楚：

1. 如何安装依赖。
2. 如何启动服务。
3. 如何指定 `.ply` 文件路径。
4. 如何端口转发。
5. 键盘操作说明。
6. 如何截图。
7. 如何保存/加载 camera JSON。
8. 常见问题：

   * PLY 太大加载慢。
   * 点云太密导致浏览器卡。
   * Safari WebGL 兼容性问题。
   * 远程服务器无 CUDA 不影响，因为渲染在浏览器端完成。

---

## 15. 最小可用版本要求

请优先实现一个 MVP，功能包括：

1. `python app.py --ply xxx.ply --port 7860`
2. 浏览器加载并显示 PLY。
3. 支持 WASD 平移。
4. 支持 IJKL 旋转。
5. 支持显示当前 camera position/yaw/pitch。
6. 支持截图导出 PNG。
7. 支持 copy camera JSON。

MVP 完成后，再继续实现：

1. 上传 PLY。
2. 保存/加载 camera JSON。
3. point size / FOV / speed UI 调节。
4. axis/grid 开关。
5. 更好的 mesh 光照。
6. 大点云降采样或 LOD。

---

## 16. 验收标准

### 必须通过

1. 给定一个 `.ply` 文件路径，服务能正常启动。
2. 本地浏览器通过端口转发能打开页面。
3. 页面能显示 `.ply`。
4. 按 `W/S/A/D` 可以移动相机。
5. 按 `I/J/K/L` 可以旋转相机。
6. 页面实时显示相机参数。
7. 点击截图按钮能下载 PNG。
8. 点击复制按钮能复制当前相机 JSON。
9. 整个流程不依赖服务器 GUI。
10. AMD GPU / 无 CUDA 环境下也能使用。

### 可选加分

1. 支持拖拽上传 PLY。
2. 支持加载 camera JSON。
3. 支持不同 point size。
4. 支持切换 Z-up / Y-up。
5. 支持导出固定分辨率截图。
6. 支持自动裁剪/居中模型。
7. 支持 mesh 和 point cloud 自动判断。
8. 支持显示坐标轴和网格。

---

## 17. 实现注意事项

1. 不要把服务器端 Open3D 窗口作为核心方案，因为远程 headless 环境容易失败。
2. 不要依赖 CUDA。
3. 不要假设服务器有显示器。
4. PLYLoader 加载大文件时可能卡，需要先保证中小文件可用。
5. 如果点云很大，后续可以增加随机下采样选项。
6. 相机控制不要用 OrbitControls 作为唯一方案，因为我需要 WASD+IJKL 类似游戏相机的操控。
7. 截图最好用浏览器端 canvas 导出。
8. 对于透明背景或白底黑点等需求，后续可以再加参数。
9. 默认使用 Z-up，因为很多 3D/点云数据是 Z 轴向上。
10. 保持代码简洁，优先保证可用。

---

## 18. 期望交付

请交付完整项目代码，包括：

```text
app.py
requirements.txt
README.md
static/index.html
static/main.js
static/style.css
```

并确保可以通过以下命令运行：

```bash
pip install -r requirements.txt
python app.py --ply /path/to/example.ply --host 0.0.0.0 --port 7860
```

浏览器打开：

```text
http://127.0.0.1:7860
```

即可交互查看 PLY、用 WASD+IJKL 控制相机，并导出截图。

我建议你让 Claude **先做 MVP，不要一上来搞全功能**。核心就一句话：**Three.js 浏览器端渲染，FastAPI 只负责发文件，WASD+IJKL 实现 free camera，截图用 canvas 导出。**
