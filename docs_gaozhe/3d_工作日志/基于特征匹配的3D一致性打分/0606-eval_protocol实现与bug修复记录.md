# 0606 - eval_protocol.py 实现与 Bug 修复记录

## 1. 背景

根据 [【Eval Protocol】计划书.md](./【Eval%20Protocol】计划书.md) 的设计，需要实现基于特征匹配的 3D 一致性评分 pipeline。上一个 Claude Code session 已完成脚本编写和首次运行，但被 kill 未留交接文档。本文档补全记录。

---

## 2. 已完成的实现 (上一 session)

### 2.1 脚本

`scripts/eval_protocol.py` — 单文件实现，包含计划书要求的所有模块：

| 模块 | 函数/类 | 对应计划书章节 |
|------|---------|---------------|
| video_io | `sample_pred_frames()`, `load_gt_frames()` | §4 Pred Frame Sampling |
| landmark | `load_landmarks()`, `make_landmark_mask()`, `scale_landmark_boxes()` | §5 Landmark Region Mask |
| matcher | `ORBMatcher` class, `compute_match_score()` | §6 Frame-to-Frame Matching |
| retrieval | `retrieve_best_gt()` | §7 GT Frame Retrieval |
| loss | `compute_frame_loss()` | §8 Consistency Loss |
| aggregation | `aggregate()` | §9 Voting / Aggregation |
| visualize | `draw_match_debug()`, `save_debug_frames()`, `generate_html()` | §10 输出 |

未拆分为 `roam_eval/` 包结构（计划书 §13 建议），当前以单文件实现。

### 2.2 测试数据

```
data/maybe_upload_to_3d-consistancy/
├── test_3d_consistency_pipeline.mp4   # pred video (Happy Oyster 输出)
├── landmarks.json                     # 3 个 landmark (gable_ornament, window_left, window_right)
└── gts/                               # 32 张预渲染 GT frames + cameras.json
    ├── gt_0.png ~ gt_31.png
    └── cameras.json
```

### 2.3 首次运行结果

输出目录: `outputs/eval/cottage_forward/`

```
Final Score: 0.6617
Final Loss:  0.413
Valid Ratio:  81.25% (13/16)
```

| Sample | Pred Idx | GT Idx | LM Inliers | Reproj Err | Valid |
|--------|----------|--------|-------------|------------|-------|
| 0-6 | 0-106 | 0 | 67-80 | 1.2-1.3 | Y |
| 7 | 124 | 2 | 76 | 1.5 | Y |
| 8 | 142 | 6 | 53 | 1.9 | Y |
| 9 | 160 | 10 | 31 | 2.2 | Y |
| 10 | 178 | 15 | 30 | 2.2 | Y |
| 11 | 195 | 17 | 36 | 2.4 | Y |
| 12 | 213 | 17 | 15 | 2.2 | Y |
| 13 | 231 | 24 | 6 | 2.0 | N |
| 14 | 249 | 30 | 0 | 1.7 | N |
| 15 | 267 | 30 | 0 | 2.4 | N |

后 3 帧 invalid，符合预期: 相机走远后 landmark 可能已不在视野中心或被严重透视变形。

---

## 3. Bug: 可视化中 landmark bbox 在 GT 帧上位置偏移

### 3.1 现象

查看 `outputs/eval/cottage_forward/debug_matches/match_000_gt000.png`，发现左右拼接图中:
- 左侧 (pred frame): landmark 绿框位置正确
- 右侧 (GT frame): landmark 绿框位置明显偏移

### 3.2 根因

**pred video 和 GT frames 分辨率不同，但 `draw_match_debug()` 对 GT 帧的 bbox 缩放因子算错了。**

分辨率对比:

| 来源 | 分辨率 | Aspect Ratio |
|------|--------|-------------|
| Pred video | 1296x720 | 1.8000 |
| GT frames | 1920x1080 | 1.7778 |
| Landmarks 参考 | 1920x1080 | 1.7778 |

`main()` 中 landmark boxes 先从参考分辨率 (1920x1080) 缩放到 pred 分辨率 (1296x720):

```python
landmark_boxes_pred = scale_landmark_boxes(landmarks_data, pred_h, pred_w)
# 例: gable_ornament [890,70,990,170] → [601,47,668,113]
```

然后 `draw_match_debug()` 对这组 pred-resolution boxes 分别用不同 scale factor 缩放到可视化尺寸:

```python
sx_p = 640 / 1296  # = 0.494  (pred → viz)
sx_g = 640 / 1920  # = 0.333  (gt → viz)  ← 错！boxes 是 pred 坐标，不是 gt 坐标
```

以 gable_ornament 为例:
- Pred 侧: 601 * 0.494 = **297px** (正确)
- GT 侧:   601 * 0.333 = **200px** (偏左 ~100px!)

正确的 GT 侧位置应该是从参考坐标 890 直接缩放: 890 * (640/1920) = **297px**。

### 3.3 对 matching 结果的影响

matching 逻辑本身不受此 bug 影响。`retrieve_best_gt()` 中 pred 和 GT 都 resize 到同一 target_size (960x540)，boxes 从 pred 坐标缩放到 target:

```
box_x_pred * (target_w / pred_w) = (ref_x * pred_w / ref_w) * (target_w / pred_w) = ref_x * target_w / ref_w
```

数学上等价于从参考坐标直接缩放，所以 inlier 判定和 match score 是正确的。只是可视化的 GT 侧绿框画错了位置。

### 3.4 修复

改为全链路使用参考分辨率 (landmarks.json 中的 image_width/image_height) 的原始 bbox，在需要时从参考坐标直接缩放到 target:

```python
# 修复前 (main):
landmark_boxes_pred = scale_landmark_boxes(landmarks_data, pred_h, pred_w)

# 修复后 (main):
ref_boxes = [(lm["bbox_xyxy"][0], ...) for lm in landmarks_data["landmarks"]]
ref_size = (landmarks_data["image_width"], landmarks_data["image_height"])
```

```python
# 修复前 (draw_match_debug): 对 pred/GT 各用不同 scale
sx_p = target[0] / pred_w;  sx_g = target[0] / gt_w

# 修复后: 统一从参考坐标缩放
boxes_viz = _scale_boxes(ref_boxes, ref_size, target_size)
# pred 和 GT 都画同一组 boxes_viz
```

涉及改动的函数:
- `_scale_boxes_to_target()` → 重命名为 `_scale_boxes(boxes, src_wh, dst_wh)`
- `retrieve_best_gt()` — 接受 `ref_boxes, ref_size` 替代 `landmark_boxes`
- `draw_match_debug()` — 接受 `ref_boxes, ref_size`，统一缩放
- `save_debug_frames()` — 透传 `ref_boxes, ref_size`
- `main()` — 提取 ref_boxes/ref_size，不再预缩放到 pred 分辨率

---

## 4. 已知局限

1. **Aspect ratio 轻微失真**: pred (1.80) 和 GT (1.778) 强制 resize 到同一 target_size 时，pred 帧会有 ~1.2% 的水平压缩。对 ORB 匹配影响很小，后续可改用 letterbox 消除。

2. **首帧 bbox 不跟踪**: 所有帧都用首帧的 landmark 框，相机走远后 landmark 超出框范围，matching 质量下降（计划书 §5.2 已说明，第一版不要求跟踪）。

3. **无 match line 可视化**: debug 图只画了 landmark 框，未画 ORB 匹配连线。需要时可用 `cv2.drawMatches()` 补上。

4. **单文件结构**: 未拆分为 `roam_eval/` 包。功能完整但可维护性待改善。

---

## 5. Landmark 重新标注

修复 bbox 缩放 bug 后发现，原有的 landmark 坐标本身也有偏移（上一 session 标注不准）。重新标注并新增石桥 landmark：

| Landmark | 旧坐标 (bbox_xyxy) | 新坐标 (bbox_xyxy) | 说明 |
|----------|-------------------|-------------------|------|
| gable_ornament | [890,70,990,170] | [1040,78,1142,170] | 右移 ~150px |
| window_left | [800,185,930,315] | [962,208,1082,368] | 右移 ~160px，扩大 |
| window_right | [940,185,1065,315] | [1108,208,1232,368] | 右移 ~170px，扩大 |
| stone_bridge | (无) | [1375,488,1585,665] | 新增：石桥拱门 |

重新标注后的评测结果：

```
Final Score: 0.6347
Final Loss:  0.4546
Valid Ratio:  87.50% (14/16)  ← 比旧标注的 81.25% 提升
```

Valid Ratio 提升原因：新增石桥 landmark 在相机走近时仍提供匹配点。

---

## 6. GT 帧间 Bbox 传播 (链式 Homography)

### 6.1 问题

固定 bbox 在相机前进后完全脱靶：sample 8 开始 landmark 已不在框内，"landmark inlier" 计数没有意义。

### 6.2 实现

新增 `propagate_gt_boxes()` 函数：

```
GT frame 0 → GT frame 1 → GT frame 2 → ... → GT frame N
         H_01           H_12           H_(N-1,N)
```

1. 对每对相邻 GT 帧 (i, i+1) 做 ORB 匹配，得到 homography H
2. 用 H 变换当前帧的 4 个 bbox 角点到下一帧
3. 取变换后角点的 axis-aligned bounding box 作为下一帧的 bbox
4. 链式传播：corners_i+1 = H * corners_i

每个 GT 帧得到自己的 landmark boxes（在 960x540 匹配分辨率下）。

### 6.3 下游适配

- `retrieve_best_gt()`: 每个 GT 帧用自己的 `gt_boxes_per_frame[gi]` 做 inlier 判定
- `draw_match_debug()`: 可视化时画匹配到的 GT 帧的传播后 boxes
- `ORBMatcher.match()`: 不变，只是传入的 boxes 不同了

### 6.4 效果

| 版本 | Valid Ratio | Final Score | 说明 |
|------|------------|-------------|------|
| 固定 bbox (旧坐标) | 81.25% | 0.6617 | 框偏 + 不跟踪 |
| 固定 bbox (新坐标) | 87.50% | 0.6347 | 框准了但不跟踪 |
| **链式 homography 传播** | **93.75%** | **0.6228** | 框跟踪到位 |

GT 检索也有改善：
- sample 4: GT 0 → **GT 1** (开始检索到更近的帧)
- sample 7: GT 2 → **GT 3**
- sample 12: GT 21 → **GT 22**
- sample 13: GT 24 → **GT 27**

### 6.5 残留问题

1. **前半段锁死 GT 0**: sample 0-3, 5-6 全匹配 GT 0。pred 视频前半段几乎没动，或 ORB 全图匹配被背景主导。
2. **最后一帧倒退**: sample 15 (pred 267) 匹配到 GT 22 而非更靠后的帧，匹配在后期崩溃。
3. **传播累积漂移**: 到 GT 28+ 时框已漂到画面边缘，长链 homography 累积误差。

---

## 7. 复现命令

```bash
# 激活环境
source .venvs/eval3d/bin/activate

# 运行评测 (exhaustive 搜索)
python scripts/eval_protocol.py \
  --pred_video data/maybe_upload_to_3d-consistancy/test_3d_consistency_pipeline.mp4 \
  --gt_bank data/maybe_upload_to_3d-consistancy/gts \
  --landmarks data/maybe_upload_to_3d-consistancy/landmarks.json \
  --num_samples 16 \
  --output outputs/eval/cottage_forward \
  --search_mode exhaustive

# 查看结果
# 浏览器打开 outputs/eval/cottage_forward/index.html
```
