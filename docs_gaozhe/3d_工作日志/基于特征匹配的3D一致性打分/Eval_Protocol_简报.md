# 3D 一致性评分 — Eval Protocol 简报 (v6 双指标)

> 2026-06-06 ~ 06-08 | PhyBench 3D一致性评估

## 一句话

ORB 匹配找到 pred→GT 对应帧后，同时输出两个灰度 LPIPS 分数：**全图 (场景级)** + **ROI patches (物体级)**。

## Pipeline 总览

```mermaid
flowchart LR
    A["Pred Video"] -->|"采样 16 帧"| B["ORB + RANSAC<br/>匹配 GT 帧"]
    C["GT Frame Bank"] --> B
    B -->|"matched"| D["双路 LPIPS 打分"]
    B -->|"collapsed"| E["两个分都记 0"]

    subgraph D["双路灰度 LPIPS"]
        D1["全图 960×540<br/>→ score_global"]
        D2["ROI 64×64 × 6<br/>→ score_roi"]
    end

    D1 --> F["聚合 mean"]
    D2 --> F
    E --> F

    style D1 fill:#0f3460,color:#4fc3f7
    style D2 fill:#1a4b8c,color:#fff
```

## 两个指标的意义

| 指标 | 全称 | 看什么 | 分数量级 |
|------|------|--------|---------|
| **score_global** | 全图灰度 LPIPS (960×540) | 整体场景布局/结构 | ~0.60-0.73 |
| **score_roi** | ROI patch 灰度 LPIPS (64×64) | 关键物体（建筑、路标）有没有变形 | ~0.71-0.90 |

两个互补：Global 对天空/远景/地面变化敏感，ROI 聚焦物体细节。

## 8 Case 综合排名

### Global Score（场景级）

| Rank | Model | Avg |
|------|-------|-----|
| 1 | HY1.5 WorldPlay | **0.7309** |
| 2 | Sana WM | 0.6769 |
| 3 | MinWM | 0.6762 (3 case) |
| 4 | Genie3 | 0.6672 (3 case) |
| 5 | Matrix Game 3 | 0.6217 |
| 6 | Happy Oyster | 0.5960 (3 case) |
| 7 | Lingbot | 0.5917 |
| 8 | YUME | 0.5825 |
| 9 | Matrix Game 2 | 0.5095 |

### ROI Score（物体级）

| Rank | Model | Avg |
|------|-------|-----|
| 1 | HY1.5 WorldPlay | **0.9012** |
| 2 | Genie3 | 0.8862 (3 case) |
| 3 | Happy Oyster | 0.8758 (3 case) |
| 4 | MinWM | 0.8722 (3 case) |
| 5 | Sana WM | 0.8572 |
| 6 | Matrix Game 3 | 0.8480 |
| 7 | Lingbot | 0.7942 |
| 8 | YUME | 0.7828 |
| 9 | Matrix Game 2 | 0.7113 |

### 排名差异亮点

```mermaid
flowchart LR
    subgraph G["Global 排名"]
        G1["1. WorldPlay"]
        G2["2. Sana WM ▲"]
        G3["3. MinWM"]
        G4["4. Genie3"]
    end
    subgraph R["ROI 排名"]
        R1["1. WorldPlay"]
        R2["2. Genie3 ▲"]
        R3["3. Happy Oyster ▲"]
        R4["4. MinWM"]
    end

    G2 -.->|"全图稳但物体细节不如"| R2
    G4 -.->|"物体好但远景偏差大"| R2

    style G1 fill:#006400,color:#fff
    style R1 fill:#006400,color:#fff
```

- **WorldPlay** 两榜均第一
- **Genie3** ROI 第 2 但 Global 第 4 → 物体保持好，远景/色调偏差拉低全图分
- **Sana WM** Global 第 2 但 ROI 第 5 → 全画面稳但物体细节不如

## 性能

| 指标 | 数值 |
|------|------|
| 单 case 评测耗时 | ~20s (双路 LPIPS batch GPU) |
| 9 model × 8 case 全量 | ~20 min |

## 复现

```bash
python scripts/eval_protocol.py \
  --pred_video shikewei_data/{model}/physics/1st_data/{scene}/{case}/video_pred.mp4 \
  --gt_bank test_suite_shikewei/physics-3d-0606/1st_data/{scene}/{case}/gt_bank \
  --num_pred_samples 16 \
  --output outputs/eval/{scene}-{case}_v6_{model}

# metrics.json → score_global + score_roi
```
