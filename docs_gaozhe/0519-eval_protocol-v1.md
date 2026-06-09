# 目标/交付物
改进scripts/eval_physics_v1.py脚本
使得prefilter阶段：
- fpv：新设计光流算法去搞
- tpv：沿用现在的vlm based judge

当然，gpt的意见要批判性吸取

# 参考：我与gpt的讨论
## Q：其实我发现了，用VLM在TPV上比较准的，FPV就用光流吧；此外，我的视频不一定是纯w也有可能是纯s纯a等，但一定是纯的

## A：GPT
对，那就很清晰了：

* **TPV：继续用 VLM validity trigger**，既然你实测比较准，就没必要硬上光流。
* **FPV：改用光流**，而且既然 action 一定是**纯单一动作**，那不只是 `w`，可以直接做成一个 **FPV action-following classifier/filter**：

  * `w`：前进
  * `s`：后退
  * `a`：左移
  * `d`：右移

这比“只判断有没有动”更自然。

---

# 核心思路：FPV 下，用光流判定视频实际 motion type 是否匹配 action condition

对于第一人称、视角方向基本固定的场景：

| action | 相机真实运动 | 画面光流典型模式                       |
| ------ | ------ | ------------------------------ |
| `w`    | 向前     | **中心向四周扩张**，radial expansion   |
| `s`    | 向后     | **四周向中心收缩**，radial contraction |
| `a`    | 向左平移   | 场景整体**向右流**为主                  |
| `d`    | 向右平移   | 场景整体**向左流**为主                  |

其中：

* `w/s` 主要看 **径向扩张/收缩**；
* `a/d` 主要看 **水平主流向**。

前进/后退的 expansion/contraction 是经典 optic flow 几何；横向平移则会产生显著的方向性流场。([Computer Science][1])

---

# 我建议你做成 4 类 motion score

给一个 FPV 视频，抽若干相邻帧对，算稠密光流 $F_t(x)=(u_t(x), v_t(x))$。

然后每一帧对提取四类 score：

```text
score_w : forward expansion score
score_s : backward contraction score
score_a : left-strafe score
score_d : right-strafe score
```

最后只判断：

> **给定 action condition，期望类的分数是不是足够高，并且明显高于其他类。**

---

# 1. 基础量：先判断视频是否真的有运动

所有 action 都先算：

$$
M_t = \operatorname{median}_{x}|F_t(x)|_2
$$

整段视频：

$$
M = \operatorname{median}_t M_t
$$

如果 $M$ 很小，说明：

* 静止；
* 几乎没响应 action；
* 只是小幅纹理闪动。

这种直接 fail。

---

# 2. `w/s`：用径向扩张 / 收缩

设图像中心为 $c$，像素位置为 $x$，径向向量：

$$
r(x)=x-c
$$

## 2.1 `w`：forward expansion

光流与“从中心向外”的方向越一致越好：

$$
R^{\text{out}}_t
================

\frac{\sum_x |F_t(x)|
\cdot
\frac{F_t(x)\cdot r(x)}
{|F_t(x)||r(x)|}}
{\sum_x |F_t(x)|}
$$

* 大于 0：整体偏外扩；
* 越大越像前进。

再配合散度：

$$
D_t =
\operatorname{median}_x
\left(
\frac{\partial u_t}{\partial x}
+
\frac{\partial v_t}{\partial y}
\right)
$$

`w` 时希望：

```text
radial outward alignment 高
divergence > 0
```

---

## 2.2 `s`：backward contraction

`score_s` 可以直接用 inward alignment：

$$
R^{\text{in}}_t = -R^{\text{out}}_t
$$

`backward` 时：

```text
radial inward alignment 高
divergence < 0
```

前进是 FoE 处向外发散，后退可看作向中心收缩。([Computer Science][1])

---

# 3. `a/d`：看水平流向

这一块其实比 `w/s` 更简单。

定义归一化水平流偏置：

$$
H_t =
\operatorname{median}_x
\frac{u_t(x)}
{|F_t(x)|_2+\epsilon}
$$

其中 $u_t(x)$ 是 x 方向光流：

* $H_t>0$：画面内容整体向**右**流；
* $H_t<0$：画面内容整体向**左**流。

注意这里是**画面流向**，和**相机运动方向相反**：

| action | 相机运动         | 场景图像流                |
| ------ | ------------ | -------------------- |
| `a` 左移 | camera left  | **flow right**，$H>0$ |
| `d` 右移 | camera right | **flow left**，$H<0$  |

所以：

```text
score_a ≈ positive horizontal flow bias
score_d ≈ negative horizontal flow bias
```

横向平移时 optic flow 会呈现明显 lateral motion 结构；真实场景里由于深度差异，并非严格全局平移，但主符号通常稳定。([Sage Journals][2])

---

# 4. 最推荐的最终判定：expected action vs competing actions

你已知每个视频的 action condition，比如 `w`。
那不要只看“score_w > threshold”，最好再加一个 **margin**：

## 对 `w` 视频

```python
valid_w = (
    motion_energy > tau_motion
    and score_w > tau_w
    and score_w > max(score_s, score_a, score_d) + tau_margin
)
```

## 对 `s/a/d` 同理

```python
valid_action = (
    motion_energy > tau_motion
    and score_expected > tau_expected
    and score_expected > max(score_other_actions) + tau_margin
)
```

这很重要，因为生成视频里可能会出现：

* 明明 condition 是 `w`，但画面主要是横移；
* 明明是 `a`，但模型生成了前进；
* 几乎不动，但局部纹理漂移让某个 score 偶然偏高。

用“**期望类必须压过其他类**”会稳很多。

---

# 5. 我建议的 feature 设计

你可以先不用训练模型，手工规则就行。
每个视频提取这些特征：

```text
motion_energy

radial_outward_score
radial_inward_score

positive_divergence_ratio
negative_divergence_ratio

horizontal_right_score
horizontal_left_score

temporal_consistency
```

其中：

### `w`

```text
score_w =
  radial_outward_score
  + λ1 * positive_divergence_ratio
```

### `s`

```text
score_s =
  radial_inward_score
  + λ1 * negative_divergence_ratio
```

### `a`

```text
score_a =
  horizontal_right_score
  - λ2 * |divergence|
```

### `d`

```text
score_d =
  horizontal_left_score
  - λ2 * |divergence|
```

对 `a/d` 减去 $|divergence|$ 是因为：
如果一个视频强烈 expansion，它更像 `w`，不该误判成横移。

---

# 6. 实际工程里，我会这样实现

## 输入

```json
{
  "viewpoint": "first_person",
  "action": "w"
}
```

## 输出

```json
{
  "valid": true,
  "predicted_motion": "w",
  "expected_action": "w",
  "scores": {
    "w": 0.71,
    "s": -0.42,
    "a": 0.08,
    "d": 0.05
  },
  "motion_energy": 4.31
}
```

这样以后 debug 非常方便。

---

# 7. JSON trigger 也可以设计成这样

```json
{
  "id": "t1",
  "role": "validity",
  "type": "fpv_optical_flow_action_following",
  "expected_action": "w",
  "expected_answer": "yes",
  "scoring_args": {
    "flow_model": "raft",
    "num_frame_pairs": 8,
    "sampling_strategy": "uniform",
    "metrics": [
      "motion_energy",
      "radial_outward_score",
      "radial_inward_score",
      "horizontal_right_score",
      "horizontal_left_score",
      "divergence_score",
      "temporal_consistency"
    ],
    "decision_rule": {
      "min_motion_energy": "auto_or_calibrated",
      "expected_score_threshold": "auto_or_calibrated",
      "margin_over_other_actions": "auto_or_calibrated"
    }
  }
}
```

---

# 8. 一个提醒：`a/d` 比 `w/s` 更容易受场景影响

`w/s` 的 expansion/contraction 特征相对“物理结构化”；
`a/d` 更容易被这些因素干扰：

* 场景一侧近景物体很多；
* 镜头轻微 yaw；
* 视频里有大物体横向运动；
* 左右侧纹理分布不平衡。

所以我建议：

* **第一版 `w/s` 你可以对规则更有信心；**
* **`a/d` 也能做，但阈值需要更认真校准。**

不过你说 action 一定是纯的，这非常有利，因为 `a/d` 不需要处理“斜着走”“同时前进+左移”这种混合运动。

---

# 9. 我建议你现在的评测体系改成

```text
TPV:
  VLM-based validity trigger
  - "Does the controlled object move in the intended direction?"

FPV:
  Optical-flow-based validity trigger
  - classify actual motion among {w, s, a, d, static/unclear}
  - valid iff predicted motion == expected action
```

这里 **FPV 的光流模块不要只输出 yes/no**，最好输出：

```text
{w, s, a, d, static, uncertain}
```

然后：

```text
valid = (predicted_action == condition_action)
```

这会比给每种 action 单独写一套二分类阈值更清爽，也更容易 debug。

---

## 我对这件事的最终建议

你现在可以定方案了：

> **TPV 继续用 VLM；FPV 改成基于光流的 5 类运动判定器：`w/s/a/d/static-or-uncertain`。**

其中：

* `w`：径向外扩；
* `s`：径向内缩；
* `a`：画面主流向右；
* `d`：画面主流向左；
* `static/uncertain`：运动太弱或各类 score 无明显优势。

这套比“问 VLM 是否向前”会稳得多，而且天然支持你所有纯 action condition。

[1]: https://cs.stanford.edu/people/eroberts/courses/soco/projects/1997-98/computer-vision/motion.html?utm_source=chatgpt.com "Focus of Expansion"
[2]: https://journals.sagepub.com/doi/10.1177/2041669517736072?utm_source=chatgpt.com "Peripheral Visual Cues Contribute to the Perception of ..."

