# 参考

docs_gaozhe/3d_工作日志/0605-3d_viewer_开发记录-四阶段.md（里面有预渲染gt frames是怎么来的；例子可看：data/maybe_upload_to_3d-consistancy/gts）

来自happy-oyster的视频：/mnt/xlab-nas-wm/gaozhe.gz/codes/PlayGround/Attempts_On_PhyBench_Design/data/maybe_upload_to_3d-consistancy/test_3d_consistency_pipeline.mp4


---

# 【Eval Protocol】计划书.md

## 1. 目标

本评测协议用于 ROAM Bench 中的第一版几何/物理一致性评估。

当前不使用 ViPE 估计 pred video 的 camera pose，而是利用已知 action 先验和预渲染 GT frame bank，将评测问题转化为：

```text
pred sampled frame → 在预渲染 GT frames 中检索最匹配 frame → 计算二者在 landmark 区域的一致性损失
```

最终输出所有 sampled frames 的一致性损失的投票均值，作为该 pred video 的 evaluation score。

核心目标：

```text
1. 避免 ViPE 尺度估计不准带来的误差。
2. 避免 pred pose 和 GT pose 难以直接对齐的问题。
3. 通过 landmark 区域的点匹配，评估 WM 生成视频是否保持场景几何一致性。
4. 第一版只支持简单 action，例如 pure W / pure A / pure D / small yaw。
```

---

## 2. 输入

### 2.1 WM 生成的 pred video

输入路径示例：

```text
/path/to/pred_video.mp4
```

要求：

```text
1. pred video 是 World Model 根据首帧图像和 action 生成的视频。
2. 视频长度可以和 GT bank 不完全一致。
3. 评测时只抽取 number_of_sampling_frames 个 pred frames。
```

---

### 2.2 预渲染 GT frames

输入路径示例：

```text
/path/to/gt_bank/
├── frame_000000.png
├── frame_000001.png
├── frame_000002.png
└── ...
```

说明：

```text
1. GT frames 是从同一个 3D 场景中，按照预定义轨迹渲染得到的 candidate frames。
2. GT frames 可以比 pred video 更密集。
3. GT frames 不要求和 pred frame 一一对应。
4. 对每个 sampled pred frame，需要从 GT frames 中检索最匹配的 frame。
```

第一版可以假设 GT bank 只有一条轨迹。

后续可以扩展为多条候选轨迹：

```text
gt_bank/
├── traj_000/
│   ├── frame_000000.png
│   └── ...
├── traj_001/
└── traj_002/
```

---

### 2.3 number of sampling frames

配置字段：

```yaml
number_of_sampling_frames: 16
```

说明：

```text
1. 从 pred video 中均匀采样指定数量的 frames。
2. 如果 pred video 总帧数为 T，采样 N 帧，则采样 index 为 linspace(0, T-1, N)。
3. 第一版建议 N = 8 / 16 / 24。
4. N 越大越稳定，但评测耗时越高。
```

推荐默认值：

```text
number_of_sampling_frames = 16
```

---

### 2.4 首帧 landmark 标注框

输入路径示例：

```text
/path/to/landmarks.json
```

说明：

```text
landmark 标注框表示哪些区域会作为点匹配的主要基准。
```

标注格式：

```json
{
  "scene_id": "example_scene",
  "reference_frame": "first_frame.png",
  "image_width": 1200,
  "image_height": 777,
  "landmarks": [
    {
      "id": "clock_001",
      "type": "box",
      "label": "clock",
      "bbox_xyxy": [637, 123, 684, 176],
      "weight": 1.0,
      "note": "clock on the building facade"
    },
    {
      "id": "window_001",
      "type": "box",
      "label": "window",
      "bbox_xyxy": [574, 234, 648, 322],
      "weight": 1.0,
      "note": "left window"
    },
    {
      "id": "window_002",
      "type": "box",
      "label": "window",
      "bbox_xyxy": [667, 240, 738, 326],
      "weight": 1.0,
      "note": "right window"
    }
  ]
}
```

第一版只要求支持 `box` 类型 landmark。

---

## 3. 中间流程

整体流程：

```text
pred video
  ↓
uniform sample N frames
  ↓
for each sampled pred frame:
    use landmark regions as matching basis
    search best-matched GT frame from pre-rendered GT frames
    compute consistency loss between pred frame and matched GT frame
  ↓
aggregate losses by voting / mean
  ↓
output final score
```

---

## 4. Pred Frame Sampling

### 4.1 输入

```text
pred_video.mp4
number_of_sampling_frames = N
```

### 4.2 输出

```text
sampled_pred_frames/
├── pred_sample_000.png
├── pred_sample_001.png
├── pred_sample_002.png
└── ...
```

同时保存采样信息：

```json
{
  "pred_video": "/path/to/pred_video.mp4",
  "num_total_frames": 121,
  "number_of_sampling_frames": 16,
  "sampled_indices": [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120]
}
```

---

## 5. Landmark Region Mask

### 5.1 基本做法

根据 `landmarks.json` 生成二值 mask。

```text
mask = 1：landmark box 内部区域
mask = 0：非 landmark 区域
```

第一版所有 pred frame 和 GT frame 都使用首帧 landmark boxes 对应的 mask。

### 5.2 为什么第一版可以先这样做

对于 simple action，例如 pure W / small strafe / small yaw，landmark 在画面中不会剧烈移动。第一版可以先用首帧框作为 matching prior。

后续可以扩展为：

```text
1. 在 GT frames 中根据已知相机轨迹投影 landmark 位置。
2. 使用 feature tracking 传播 landmark boxes。
3. 使用 detector / SAM 自动重新定位 landmark object。
```

---

## 6. Frame-to-Frame Matching

### 6.1 任务定义

对于每个 sampled pred frame $P_i$，从 GT frame bank 中找到最匹配的 GT frame $G_j$：

```text
best_gt_idx = argmax_j MatchScore(P_i, G_j | landmark_mask)
```

输出 frame pair：

```text
(P_i, G_best)
```

---

### 6.2 Matching 区域

点匹配主要使用 landmark boxes 内部区域。

第一版建议实现两种模式：

```text
mode = landmark_only:
  只在 landmark mask 内提取和匹配特征点。

mode = landmark_weighted:
  全图提取特征点，但 landmark 区域内的匹配点权重更高。
```

默认使用：

```text
mode = landmark_weighted
```

原因：

```text
1. 只用 landmark 区域可能特征点太少。
2. 全图匹配容易被草地、树枝、天空等区域干扰。
3. landmark_weighted 是折中方案。
```

---

### 6.3 推荐第一版 Matcher

第一版先实现 OpenCV ORB baseline。

流程：

```text
1. 对 pred frame 和 GT frame 提取 ORB keypoints/descriptors。
2. 使用 BFMatcher 进行 descriptor matching。
3. 使用 ratio test 或 cross-check 过滤粗匹配。
4. 使用 RANSAC homography 过滤 outliers。
5. 统计 inlier matches。
6. 统计有多少 inlier matches 落在 landmark boxes 内。
7. 得到 MatchScore。
```

---

### 6.4 MatchScore 定义

第一版可以定义：

```text
MatchScore(P, G) =
  num_landmark_inliers
  + alpha * num_global_inliers
  - beta * mean_reprojection_error
```

推荐默认：

```text
alpha = 0.2
beta = 0.1
```

其中：

```text
num_landmark_inliers:
  pred 和 GT 匹配点中，至少一端落在 landmark box 内的 RANSAC inlier 数量。

num_global_inliers:
  全图 RANSAC inlier 数量。

mean_reprojection_error:
  RANSAC inlier 的平均重投影误差。
```

如果实现上想更简单，第一版也可以先用：

```text
MatchScore(P, G) = num_landmark_inliers
```

---

## 7. GT Frame Retrieval

### 7.1 Exhaustive Search

最简单方式：

```text
for each sampled pred frame P_i:
    for each gt frame G_j in gt_bank:
        score_j = MatchScore(P_i, G_j)
    select G_best with highest score
```

优点：

```text
实现简单。
```

缺点：

```text
如果 GT bank 很大，耗时较高。
```

---

### 7.2 Action Prior Search

由于 action 已知，比如 pure W，匹配的 GT frame index 应该随时间大致单调递增。

因此可以加入时间先验：

```text
1. pred sample index 越靠后，匹配的 GT frame index 应越靠后。
2. 不允许后一个 sampled pred frame 匹配到明显更早的 GT frame。
3. 相邻 sampled pred frame 对应的 GT index 不应跳太远。
```

第一版可以实现 greedy monotonic search：

```text
prev_gt_idx = 0

for pred_sample_i:
    search gt_idx in [prev_gt_idx, prev_gt_idx + search_window]
    select best gt_idx
    prev_gt_idx = selected_gt_idx
```

配置：

```yaml
search:
  mode: monotonic
  search_window: 16
  allow_backward: false
```

---

### 7.3 推荐默认策略

第一版默认：

```text
mode = monotonic
search_window = 16
```

如果调试时发现匹配容易错，可以切换：

```text
mode = exhaustive
```

---

## 8. Consistency Loss

### 8.1 单个 sampled frame 的 loss

对于 sampled pred frame $P_i$ 和最匹配 GT frame $G_{m(i)}$，计算一致性损失：

```text
Loss_i = 
  w_reproj * normalized_reprojection_error
+ w_missing * missing_landmark_penalty
+ w_match * low_match_penalty
```

---

### 8.2 normalized_reprojection_error

```text
normalized_reprojection_error =
  mean_reprojection_error / image_diagonal
```

其中：

```text
image_diagonal = sqrt(width^2 + height^2)
```

---

### 8.3 missing_landmark_penalty

如果某个 landmark 区域在 pred 和 GT 中无法产生足够匹配点，则认为该 landmark 可能丢失或严重变形。

定义：

```text
missing_landmark_ratio =
  num_missing_landmarks / num_total_landmarks
```

一个 landmark 被判定 missing 的条件：

```text
该 landmark 内的 inlier match 数量 < min_landmark_inliers
```

默认：

```text
min_landmark_inliers = 3
```

---

### 8.4 low_match_penalty

如果整体匹配点数量太少，说明 pred 和 GT 的几何/外观一致性差。

定义：

```text
low_match_penalty = max(0, 1 - num_landmark_inliers / target_landmark_inliers)
```

默认：

```text
target_landmark_inliers = 30
```

---

### 8.5 单帧 loss 默认公式

```text
Loss_i =
  1.0 * normalized_reprojection_error
+ 1.0 * missing_landmark_ratio
+ 0.5 * low_match_penalty
```

---

## 9. Voting / Aggregation

### 9.1 问题

单帧匹配可能因为 motion blur、生成伪影、局部遮挡等原因失败。

因此最终指标不应该完全依赖所有 frame 的简单平均，可以使用投票均值。

---

### 9.2 有效帧判定

对于每个 sampled frame，如果满足以下条件，则认为该 frame pair 是 valid：

```text
num_landmark_inliers >= min_total_landmark_inliers
mean_reprojection_error <= max_reprojection_error
```

默认配置：

```yaml
aggregation:
  min_total_landmark_inliers: 10
  max_reprojection_error: 20.0
```

---

### 9.3 投票均值

保留 valid frame pairs，计算均值：

```text
FinalLoss = mean(Loss_i for valid frame pairs)
```

同时记录：

```text
valid_ratio = num_valid_pairs / number_of_sampling_frames
```

如果 valid_ratio 太低，说明检索整体不可靠，需要额外惩罚。

---

### 9.4 最终 Loss

```text
FinalLoss =
  mean_valid_loss
+ lambda_invalid * (1 - valid_ratio)
```

默认：

```text
lambda_invalid = 1.0
```

---

### 9.5 最终 Score

为了便于理解，可以把 loss 转成 0-1 score：

```text
FinalScore = exp(-FinalLoss)
```

其中：

```text
FinalScore 越高越好。
FinalLoss 越低越好。
```

---

## 10. 输出

### 10.1 alignment.json

记录每个 sampled pred frame 匹配到哪个 GT frame。

```json
{
  "case_id": "case_0001",
  "pred_video": "/path/to/pred_video.mp4",
  "gt_bank": "/path/to/gt_bank",
  "landmarks": "/path/to/landmarks.json",
  "number_of_sampling_frames": 16,
  "sampled_pred_indices": [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120],
  "matches": [
    {
      "sample_idx": 0,
      "pred_frame_idx": 0,
      "gt_frame_idx": 0,
      "match_score": 88.5,
      "num_global_inliers": 120,
      "num_landmark_inliers": 46,
      "mean_reprojection_error": 2.7,
      "is_valid": true,
      "loss": 0.12
    },
    {
      "sample_idx": 1,
      "pred_frame_idx": 8,
      "gt_frame_idx": 7,
      "match_score": 83.2,
      "num_global_inliers": 105,
      "num_landmark_inliers": 41,
      "mean_reprojection_error": 3.1,
      "is_valid": true,
      "loss": 0.15
    }
  ]
}
```

---

### 10.2 metrics.json

记录整个 pred video 的最终指标。

```json
{
  "case_id": "case_0001",
  "final_loss": 0.23,
  "final_score": 0.79,
  "mean_valid_loss": 0.18,
  "valid_ratio": 0.95,
  "num_valid_pairs": 15,
  "num_sampled_frames": 16,
  "mean_match_score": 75.4,
  "mean_num_global_inliers": 98.2,
  "mean_num_landmark_inliers": 34.7,
  "mean_reprojection_error": 4.2,
  "temporal_backward_count": 0,
  "temporal_jump_count": 1
}
```

---

### 10.3 HTML Debug 页面

输出路径：

```text
outputs/eval/<case_id>/index.html
```

页面内容：

```text
1. pred video path
2. gt bank path
3. landmarks path
4. number_of_sampling_frames
5. final_loss / final_score
6. valid_ratio
7. 每个 sampled pred frame 的匹配结果
```

逐帧展示：

```text
sample_idx
pred_frame_idx
gt_frame_idx
pred image
matched GT image
landmark boxes overlay
feature matches overlay
match_score
num_landmark_inliers
mean_reprojection_error
loss
is_valid
```

---

## 11. 命令行接口

建议实现脚本：

```text
scripts/eval_protocol.py
```

### 11.1 一键评测

```bash
python scripts/eval_protocol.py \
  --pred_video /path/to/pred_video.mp4 \
  --gt_bank /path/to/gt_bank \
  --landmarks /path/to/landmarks.json \
  --num_samples 16 \
  --output outputs/eval/case_0001 \
  --matcher orb \
  --search_mode monotonic
```

---

### 11.2 参数说明

```text
--pred_video:
  WM 生成视频路径。

--gt_bank:
  预渲染 GT frames 目录。

--landmarks:
  首帧 landmark 标注框 JSON。

--num_samples:
  sampled pred frame 数量。

--output:
  输出目录。

--matcher:
  第一版支持 orb。

--search_mode:
  exhaustive / monotonic。
```

---

## 12. 配置文件

也可以支持 YAML 配置：

```yaml
case_id: case_0001

input:
  pred_video: /path/to/pred_video.mp4
  gt_bank: /path/to/gt_bank
  landmarks: /path/to/landmarks.json
  number_of_sampling_frames: 16

matching:
  matcher: orb
  mode: landmark_weighted
  max_features: 5000
  ratio_test: 0.75
  ransac_threshold: 5.0

search:
  mode: monotonic
  search_window: 16
  allow_backward: false

loss:
  w_reproj: 1.0
  w_missing: 1.0
  w_match: 0.5
  min_landmark_inliers: 3
  target_landmark_inliers: 30

aggregation:
  min_total_landmark_inliers: 10
  max_reprojection_error: 20.0
  lambda_invalid: 1.0

output:
  output_dir: outputs/eval/case_0001
  save_debug_frames: true
  save_html: true
```

---

## 13. 推荐代码结构

```text
.
├── configs/
│   └── eval_protocol.yaml
├── scripts/
│   └── eval_protocol.py
├── roam_eval/
│   ├── __init__.py
│   ├── video_io.py
│   ├── landmark.py
│   ├── matcher.py
│   ├── retrieval.py
│   ├── loss.py
│   ├── aggregation.py
│   ├── visualize.py
│   └── utils.py
└── outputs/
    └── eval/
```

模块职责：

```text
video_io.py:
  读取 pred video，均匀采样 frames，读取 GT frames。

landmark.py:
  读取 landmarks.json，生成 landmark masks，绘制 landmark boxes。

matcher.py:
  实现 ORB matching，输出 inliers、reprojection error、landmark inlier count。

retrieval.py:
  对每个 sampled pred frame 从 GT bank 中检索最匹配 frame。
  支持 exhaustive 和 monotonic search。

loss.py:
  计算单个 frame pair 的 consistency loss。

aggregation.py:
  对所有 sampled frame pairs 做 valid filtering、投票均值、最终分数计算。

visualize.py:
  保存 debug image，生成 HTML 页面。

utils.py:
  文件路径、JSON/YAML 读写、日志工具。
```

---

## 14. 第一版验收标准

第一版实现完成后，需要满足：

```text
1. 输入 pred video、GT frame 目录、landmarks.json、num_samples 后可以运行。
2. 能从 pred video 中均匀采样指定数量的 frames。
3. 能读取 GT frame bank 中的 png/jpg frames。
4. 能根据 landmark boxes 构建 mask。
5. 能用 ORB 对 sampled pred frame 和 GT frame 进行匹配。
6. 能为每个 sampled pred frame 找到最匹配 GT frame。
7. 能输出 alignment.json。
8. 能输出 metrics.json。
9. 能计算 final_loss 和 final_score。
10. 能生成 HTML debug 页面。
11. 不依赖 ViPE。
12. 不依赖 3D renderer。
```

---

## 15. 暂不要求

第一版暂不要求：

```text
1. 自动渲染 GT frames。
2. 自动估计 camera pose。
3. 自动检测 landmark。
4. 自动追踪 landmark bbox。
5. 支持复杂 Z 字动作。
6. 支持多 trajectory GT bank。
7. 支持 LoFTR / LightGlue。
```

这些作为第二版扩展。

---

## 16. 关键实现原则

```text
1. 先跑通 pred-to-GT retrieval，不要一开始接 ViPE 或 3D renderer。
2. 第一版只用简单动作和单轨迹 GT bank。
3. Landmark boxes 是强先验，不是最终评测目标本身。
4. Matching 失败也要输出可解释日志，而不是直接报错。
5. HTML debug 比 final score 更重要，因为需要先人工确认匹配逻辑是否靠谱。
6. 所有超参数都必须写入 metrics.json，方便复现实验。
```

---

## 17. 最小可行 Demo

最小 demo 输入：

```text
pred_video.mp4
gt_bank/*.png
landmarks.json
num_samples = 8
```

最小 demo 输出：

```text
outputs/eval/case_0001/
├── sampled_pred_frames/
├── matched_gt_frames/
├── debug_matches/
├── alignment.json
├── metrics.json
└── index.html
```

最小 demo 成功标准：

```text
打开 index.html 后，可以看到每个 sampled pred frame 旁边都有一个 matched GT frame；
并且每一行显示该 frame pair 的 landmark matching 分数和 loss。
```
