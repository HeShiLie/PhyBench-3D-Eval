# 0607 — LPIPS 受颜色偏移干扰问题

## 1. 问题

### 1.1 现象

Case 0040 中，Genie3 的 3D 一致性（人眼判断）很好，但 LPIPS 分数偏高（0.1689），排名仅第 6/8。原因是 Genie3 会篡改首帧的颜色/色调，导致即使几何结构完全正确，LPIPS 也因为颜色差异给出较高的 distance。

### 1.2 本质原因

LPIPS（基于 AlexNet 特征）同时捕捉两类差异：

```
1. 几何/结构差异 — 形状、纹理、位置变化 → 这是我们要测的 3D 一致性
2. 外观/风格差异 — 颜色偏移、对比度、亮度变化 → 这是生成模型的风格偏差，不应惩罚
```

当前 pipeline 无法区分这两类差异，颜色偏移直接抬高了 LPIPS，对改色调的模型不公平。

### 1.3 影响范围

不只是 Genie3。任何会改变色调/对比度/白平衡的模型都会被系统性高估 LPIPS：
- 色调偏暖/偏冷
- HDR → SDR 或反向的亮度映射
- 生成模型自带的 style bias

---

## 2. 当前 LPIPS 计算流程

```python
def _crop_and_prepare(img, box, patch_size=64):
    # 从 resize 后的图上裁 bbox 区域
    crop = img[y1:y2, x1:x2]
    # resize 到 64x64
    crop = cv2.resize(crop, (64, 64))
    # BGR → RGB
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    # 归一化到 [-1, 1]
    t = torch.from_numpy(crop).float() / 255.0 * 2.0 - 1.0
    return t
```

问题出在 BGR→RGB 这一步之后直接送 LPIPS，颜色信息完整保留。

---

## 3. 候选方案

### 方案 A：灰度化

在送 LPIPS 之前，将 patch 转为灰度，然后复制到 3 通道（LPIPS 输入要求 3 通道）。

```python
# 在 _crop_and_prepare 中：
crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
crop_rgb = cv2.merge([crop_gray, crop_gray, crop_gray])
# 然后 normalize 送 LPIPS
```

**优点：**
- 实现极简，改一行
- 彻底消除颜色偏移干扰
- 只比较亮度通道的结构/纹理差异，正好是 3D 一致性关心的

**缺点：**
- 丢失了所有颜色信息，如果某个模型生成了结构正确但颜色完全错误的场景（比如天空变成红色），灰度化后不会被惩罚
- LPIPS 的 AlexNet 特征是在 RGB 图像上训练的，灰度输入可能降低其判别力

**适用性判断：**
- 我们的场景是游戏引擎渲染的 3D 场景，结构/纹理是核心信号
- "天空变红"这种极端颜色错误在实际生成模型中罕见，且本协议关注的是 3D 几何一致性，不是色彩还原度
- AlexNet 低层特征（edge/texture）在灰度上仍然有效

### 方案 B：颜色迁移（Color Transfer）

将 pred patch 的颜色分布对齐到 GT patch，再送 LPIPS。

```python
# Reinhard color transfer:
# 1. 两个 patch 转 LAB 色彩空间
# 2. 计算 pred 和 GT 各通道的 mean/std
# 3. pred 各通道: (x - pred_mean) * (gt_std / pred_std) + gt_mean
# 4. 转回 RGB，送 LPIPS
```

**优点：**
- 保留颜色维度的结构信息（比如红砖 vs 灰墙的纹理差异）
- 只消除全局色偏，局部颜色差异仍然被检测

**缺点：**
- 实现更复杂
- 如果 patch 内容差异较大（匹配不准），color transfer 会产生伪影
- 对小 patch (64x64) 统计量不稳定

### 方案 C：多通道融合

同时计算 RGB-LPIPS 和 Gray-LPIPS，加权融合：

```python
final_lpips = w_gray * lpips_gray + w_rgb * lpips_rgb
# 例如 w_gray=0.7, w_rgb=0.3
```

**优点：** 兼顾结构和颜色
**缺点：** 多一个超参数，计算量翻倍

### 方案 D：SSIM 替代 LPIPS

SSIM 分解为 luminance × contrast × structure 三个分量，可以只取 structure 分量，天然忽略亮度和对比度差异。

**优点：** 数学上干净地分离了结构和外观
**缺点：** SSIM 的感知对齐度不如 LPIPS（LPIPS 是在人类感知数据上校准的）

---

## 4. 建议

**推荐方案 A（灰度化）**，理由：

1. 我们的核心目标是 3D 几何一致性，不是色彩还原度
2. 灰度化最简单、最稳定、没有额外超参数
3. 对所有模型公平——无论模型是否改色调，都只比较结构
4. 如果后续需要评测色彩还原度，可以作为独立维度单独打分，不应混在 3D 一致性分数里

**如果灰度化判别力不够**，再考虑方案 B（color transfer）作为升级。

---

## 5. 实验验证计划

1. 在 `_crop_and_prepare` 中加灰度化选项（`--grayscale` flag）
2. 用 Genie3 和 Happy Oyster 在 0040 上对比：
   - 当前 RGB LPIPS
   - 灰度 LPIPS
3. 预期：Genie3 的 LPIPS 应该下降（颜色偏移不再被惩罚），与 Happy Oyster 差距缩小
4. 检查其他模型是否有异常变化
