# 0609 — 3D 一致性评分 Pipeline 流程图 (v7 ROI-LPIPS 匹配)

## 1. 总体流程

```mermaid
flowchart TB
    subgraph Input["输入"]
        PV["Pred Video (mp4)"]
        GB["GT Frame Bank (png)"]
        ANN["annotations.json<br/>(手动标注 ROI + ignore)"]
    end

    subgraph Preprocessing["预处理"]
        SP["均匀采样 16 帧<br/>np.linspace(0, total-1, 16)"]
        LG["加载全部 GT 帧"]
        ROI["加载手动标注的 ROI 区域<br/>(per GT frame)"]
    end

    subgraph Matching["帧匹配 (pred→GT, ROI LPIPS)"]
        EX["对每个 pred frame<br/>遍历所有 GT frames"]
        CROP["按 GT 的 ROI bbox<br/>裁剪 pred & GT patches"]
        GRAY["灰度化 → 64×64"]
        LP["LPIPS(AlexNet) 计算<br/>各 ROI 的感知距离"]
        MEAN["mean(ROI distances)<br/>→ 该 pair 的匹配分"]
        BEST["取 LPIPS 最小的 GT<br/>→ 视角最接近的帧"]
    end

    subgraph Scoring["打分"]
        GLOBAL["全图灰度 LPIPS (960×540)<br/>→ score_global"]
    end

    subgraph Aggregation["聚合"]
        AGG["final_score = mean(16帧 score_global)"]
    end

    PV --> SP
    GB --> LG
    ANN --> ROI
    SP --> EX
    LG --> EX
    ROI --> EX
    EX --> CROP --> GRAY --> LP --> MEAN --> BEST
    BEST --> GLOBAL --> AGG
```

## 2. 手动 ROI 标注 (annotations.json)

```mermaid
flowchart LR
    TOOL["roi_annotator.py<br/>(Flask web 工具)"]
    GT["GT frames 展示"]
    DRAW["用户画框<br/>ROI (green) / Ignore (red)"]
    SAVE["保存 annotations.json<br/>到 gt_bank/"]

    TOOL --> GT --> DRAW --> SAVE
```

**annotations.json 结构:**
- `roi_regions`: per GT frame，标注有意义的物体区域（建筑立面、窗户、栏杆等）
- `ignore_regions`: 全局，标注模型水印/WASD overlay 区域

**标注工具:** `scripts_gaozhe/roi_annotator.py --gt_bank_root ... --port 7861`

## 3. 帧匹配：ROI LPIPS 检索

```mermaid
flowchart TB
    subgraph ForEachPred["对每个 pred frame"]
        direction TB
        P["pred frame"]
        subgraph Search["遍历所有 GT frames"]
            GT_i["GT frame i"]
            B1["按 GT_i 的 ROI bbox<br/>裁剪 pred & GT patches"]
            B2["各 patch: BGR→Gray→64×64→[-1,1]"]
            B3["LPIPS(AlexNet)<br/>每个 ROI 一个 distance"]
            B4["mean(distances)<br/>→ 该 pair 的 ROI LPIPS"]
        end
        MIN["取 argmin(ROI LPIPS)<br/>→ 最佳匹配 GT"]
    end

    P --> Search
    GT_i --> B1 --> B2 --> B3 --> B4
    B4 --> MIN
```

**关键设计:**
- 用 GT 帧的 ROI bbox 位置裁剪 pred 帧（两侧用相同 bbox 坐标）
- 灰度化消除颜色偏移干扰
- LPIPS 衡量感知相似度，比 ORB 特征匹配更适合跨视角/跨模型对比
- 选 LPIPS 最小的 GT = 视角最接近的帧

**为什么不用 ORB 匹配了:**
- ORB + Homography 假设平面变换，不适合前进运动（3D 视差）
- 背景草地/树木的重复纹理主导匹配，把 RANSAC 带偏
- 手动 ROI 标注暴露了 ORB 匹配一直不准的问题

## 4. 打分：全图 LPIPS

```mermaid
flowchart LR
    PAIR["匹配好的 pred-GT pair"]
    R1["两帧 resize 到 960×540"]
    R2["全图灰度化 → 3ch"]
    R3["归一化 [-1,1]"]
    R4["LPIPS(AlexNet)"]
    R5["score_global = max(0, 1-LPIPS)"]

    PAIR --> R1 --> R2 --> R3 --> R4 --> R5
```

## 5. 聚合

```mermaid
flowchart LR
    F["16 个 pred frames"]
    S["各帧 score_global"]
    AGG["final_score = mean(16 个 score_global)"]

    F --> S --> AGG
```

## 6. 匹配 vs 打分 分离

| 阶段 | 用什么 | 为什么 |
|------|--------|--------|
| **匹配** | ROI LPIPS (局部 patch) | 找视角最接近的 GT 帧；只看有意义的物体区域，避免被背景误导 |
| **打分** | 全图 LPIPS (全局) | 评估整体 3D 一致性；匹配已经对齐了视角，全图比较更全面 |

## 7. 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 匹配方式 | ROI LPIPS 检索 | 替代 ORB+RANSAC；感知级匹配更准，对视角变化鲁棒 |
| ROI 来源 | 手动标注 (annotations.json) | 自动检测选草地/树木没意义；手动选建筑/物体更有语义 |
| 匹配用灰度 | 是 | 消除模型颜色偏移（如 Genie3 改色调） |
| 打分用全图 | 是 | 匹配对齐视角后，全图 LPIPS 衡量整体一致性 |
| Patch 大小 | 64×64 | ROI 裁剪后统一 resize，送 LPIPS |

## 8. 版本演进

| 版本 | 匹配 | ROI | 打分 | 问题 |
|------|------|-----|------|------|
| v1-v2 | ORB exhaustive | 手动 landmarks / 自动检测 | LPIPS RGB | landmarks 漂移；ORB 不准 |
| v3 | ORB + ROI verification + monotonic | 自动检测 | LPIPS gray | 自动检测选草地；仍不够准 |
| v4-v6 | ORB + ROI verification | 自动/手动 | LPIPS gray (global+ROI) | 手动 ROI 暴露 ORB 匹配根本不准 |
| **v7 (当前)** | **ROI LPIPS 检索** | **手动标注** | **全图 LPIPS gray** | — |
