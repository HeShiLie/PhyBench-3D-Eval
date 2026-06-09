# 目标/交付物

交付v2脚本

## eval逻辑层
基于scripts/eval_physics_v1.py脚本进行修改：
力学类的考察，感觉是一个视频去抽关键帧去判断“剧本”有没有发生，所以：
- 力学考察一般一个视频要么0分要么1分，反正比较稀疏

光学类，比如反射，我感觉完全可以更密集的抽帧，然后每个帧问下：
- 是否合理（当然具体问题具体分析）：二值问题
- 然后所抽的帧投票平均个分
- 这样光学类的视频分就是稠密的了

## metadata层
我们的metadata里缺失里考点的taxonomy这个metadata，需要你补充（test_suite/physics-v5）

## 参考：我的taxonomy

### FPV
■ FPV
■ 受考察物理事件：力学（20）：光学（8）
    ● 碰撞(4): 穿模(6): 场地形变(2):自体重力(6):自体浮力(2):反射(4):遮挡(4)
        ○ 碰撞：
            ■ Landscape-0000
            ■ Landscape-0001
            ■ Urban-0000
            ■ Urban-0001
            ■ Urban-0007
            ■ Urban-0009
        ○ 穿模:
            ■ Urban-0003
            ■ Indoor-0000
            ■ Indoor-0001
            ■ Indoor-0002
            ■ Indoor-0003
            ■ Indoor-0004
        ○ 场地形变:
            ■ Landscape-0005
            ■ Landscape-0006
        ○ 自体重力:
            ■ Landscape-0002
            ■ Urban-0002
            ■ Landscape-0007
            ■ Landscape-0008
            ■ Landscape-0009
            ■ Landscape-0010
        ○ 自体浮力:
            ■ Landscape-0003
            ■ Landscape-0004
        ○ 反射：
            ■ Urban-0004
            ■ Urban-0005
            ■ Urban-0011
            ■ Urban-0012
        ○ 遮挡：
            ■ Urban-0006
            ■ Urban-0008
            ■ Urban-0009
            ■ Urban-0010

### TPV
■ TPV **（不全）**
■ 受考察物理事件：力学（28）：光学（8）
    ● 碰撞(12): 穿模(4): 场地形变(4):自体重力(4):自体浮力(4):反射(4):遮挡(4)
        ○ 碰撞：
            ■ Landscape-0000
            ■ Landscape-0001
            ■ Urban-0000
            ■ Urban-0001
            ■ Urban-0007
            ■ Urban-0009
        ○ 穿模:
            ■ Urban-0003
            ■ Indoor-0000
        ○ 场地形变:
            ■ Landscape-0005
            ■ Landscape-0006
        ○ 自体重力:
            ■ Landscape-0002
            ■ Urban-0002
        ○ 自体浮力:
            ■ Landscape-0003
            ■ Landscape-0004
        ○ 反射：
            ■ Urban-0004
            ■ Urban-0005
        ○ 遮挡：
            ■ Urban-0006
            ■ Urban-0008

**全的在docs_gaozhe/0521-step1-考题补救.md里**

---

## 执行总结 (2026-05-22)

### 交付物

1. **`scripts/eval_physics_v2.py`** — 新评估脚本
2. **physics-v5 全 66 个 metadata.json** — 已补充 `taxonomy` 字段

### metadata 层改动

每个 metadata.json 新增：
```json
"taxonomy": {
  "domain": "mechanics",       // 或 "optics"
  "category": "collision"      // 7种：collision/clipping/terrain_deformation/gravity/buoyancy/reflection/occlusion
}
```

分布：mechanics=50, optics=16

### eval_v2 核心变化

| 维度 | v1 | v2 |
|------|----|----|
| 力学评分 | batch+聚合 → 0/1 | 不变（binary） |
| 光学评分 | 同力学 | 稠密抽帧 → 逐帧VLM投票 → 平均分(0~1) |
| taxonomy 感知 | 无 | 读 metadata.taxonomy.domain 分路 |
| 输出 score | -1/0/1 (int) | -1 / 0~1 (float) |
| 结果统计 | 仅总量 | 按 domain/category 分组统计 |

### 新增 CLI 参数

- `--optics_fps` (default 5.0): 光学类稠密抽帧的 fps

### 补充功能 (2026-05-23)

- **视频缺失自动跳过**：当目标视频文件不存在时，该 case 被跳过（不记入任何分数统计），日志输出 `[SKIP]`。结果 JSON 的 summary 中新增 `skipped_cases` 字段记录跳过数量。

### 用法示例

```bash
python scripts/eval_physics_v2.py \
    --api_key "JZNLQIi0Wk4yspyiHpuCqoxj" \
    --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
    --model "qwen3-vl-plus" \
    --test_bank_dir ./test_suite/physics-v5 \
    --video_root ./outputs/happy_oyster \
    --output_dir ./results \
    --num_frames 8 \
    --optics_fps 5 \
    --case_id physics-1st_data-Urban-0012
```