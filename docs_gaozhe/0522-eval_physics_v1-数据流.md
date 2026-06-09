# eval_physics_v1.py 数据流逻辑

## 整体流程概览

```
CLI args
  │
  ▼
┌─────────────────┐
│   main()        │
│ 初始化 OpenAI   │
│ 发现测试用例     │
└────────┬────────┘
         │ for each (case_id, json_path)
         ▼
┌─────────────────────────┐
│   evaluate_case()       │
│   读取 meta.json        │
│   推断 viewpoint        │
│   遍历 triggers         │
└────────┬────────────────┘
         │ for each trigger
         ▼
   ┌─────┴──────────────────────────────┐
   │ FPV + validity?                    │
   │   YES → evaluate_trigger_optical_flow()
   │   NO  → evaluate_trigger_batched()  │
   └────────────────────────────────────┘
         │
         ▼
┌──────────────────┐
│ 汇总分数 & 输出  │
│ print_summary()  │
│ 写入 JSON 结果   │
└──────────────────┘
```

---

## 阶段 1: 初始化与用例发现

### main()

1. 解析 CLI 参数（api_key, base_url, model, test_bank_dir, video_root, case_id, num_frames, max_resolution, output_dir）
2. 创建 `OpenAI` client；若未指定 model 则通过 `client.models.list()` 自动探测
3. 调用 `discover_cases()` 递归扫描 `test_bank_dir` 下所有 `meta.json`

### discover_cases(test_bank_dir, case_id)

- 输入: 测试用例根目录 + 可选 case_id 过滤器
- 行为: `Path(test_bank_dir).rglob("meta.json")`，读取每个 JSON 中的 `case_id` 字段
- 过滤: 精确匹配 或 前缀匹配（`case_id + "-"`）
- 输出: `[(case_id, json_path), ...]`

---

## 阶段 2: 单用例评估

### evaluate_case(client, model, case_config, video_path, ...)

**输入:**
- `case_config`: meta.json 的完整内容（含 `case_id`, `triggers`, 可选 `viewpoint`）
- `video_path`: 由 `video_root + case_config["video_relative_path"]` 拼接

**核心流程:**

1. **推断视角** → `infer_viewpoint()` 返回 `"fpv"` 或 `"tpv"`
   - 优先级: config 中显式字段 > case_id 含 "1st_data"/"3rd_data" > json_path 路径含关键词
2. **读取视频元信息** → decord 获取 fps、总帧数、时长
3. **遍历 triggers** → 每个 trigger 独立决定评估方式

**Trigger 分路:**

| 条件 | 评估方式 |
|------|---------|
| `role == "validity"` 且 `viewpoint == "fpv"` | optical flow |
| 其他所有 trigger | VLM 批量查询 |

4. **计分逻辑:**
   - 任一 validity trigger 不通过 → `score = -1`（标记 invalid，提前跳出）
   - 所有 score trigger 都通过 → `score = 1`
   - 否则 → `score = 0`

---

## 阶段 3A: 光流评估路径 (FPV validity)

### evaluate_trigger_optical_flow(video_path, trigger, case_dir)

```
trigger["expected_action"] 或 action_easy.json
          │
          ▼
resolve_expected_action() → "w"/"s"/"a"/"d"
          │
          ▼
evaluate_fpv_action_following(video_path, expected_action, ...)
          │
          ▼
predicted_motion == expected_action ?
   YES → final_answer = "yes"
   NO  → final_answer = "no"
          │
          ▼
final_matched = (final_answer == trigger["expected_answer"])
```

不调用 VLM，纯本地计算。

---

## 阶段 3B: VLM 批量查询路径

### Step 1: resolve_sampling_args(trigger, global_num_frames, duration, fps)

确定该 trigger 的帧采样策略:

| 优先级 | 来源 | 说明 |
|--------|------|------|
| 1 | `trigger.sampling_args.num_frames` | 直接指定帧数 |
| 2 | `trigger.sampling_args.fps` | 密度控制，`ceil(duration * fps)` |
| 3 | CLI `--num_frames` | 全局回退值 |

同时解析: `max_frames_per_request`（批次大小）、`answer_aggregation`（聚合模式）

### Step 2: extract_frames(video_path, num_frames, max_resolution)

```
video (decord) → uniform sampling → N 帧 numpy
   → PIL resize (长边 ≤ max_resolution)
   → JPEG base64 编码
   → [{frame_base64, timestamp_sec, frame_index}, ...]
```

### Step 3: evaluate_trigger_batched(client, model, frames_data, trigger, sampling_config)

```
frames 按 max_frames_per_request 分批
    │
    ▼ for each batch
build_vlm_message(batch_frames, question, duration, fps)
    │
    ▼
query_vlm(client, model, messages) → raw text
    │
    ▼
parse_yes_no(raw_text) → "yes" / "no" / "unclear"
    │
    ▼ Early-exit:
    │   any_yes 模式: 遇到 "yes" 立即返回
    │   all_yes 模式: 遇到 "no"  立即返回
    │
    ▼ 所有 batch 完成后
aggregate_answers(batch_answers, mode) → final_answer
    │
    ▼
final_matched = (final_answer == trigger["expected_answer"])
```

### 聚合逻辑 (aggregate_answers)

| 模式 | 返回 "yes" | 返回 "no" | 返回 "unclear" |
|------|-----------|----------|---------------|
| `any_yes` | 任一 batch 为 yes | 全部 batch 为 no | 其他情况 |
| `all_yes` | 全部 batch 为 yes | 任一 batch 为 no | 其他情况 |

---

## 阶段 4: 结果输出

### print_summary(results)

终端打印: 总数 / 有效 / 无效 / 通过 / 失败 / 平均分，以及每个 case 的逐 trigger 详情。

### print_fpv_debug_table(results)

仅在存在光流评估结果时打印，显示所有 FPV case 的 expected/predicted action、motion energy、各方向得分，用于阈值校准。

### JSON 输出

写入 `output_dir/eval_results_{timestamp}.json` + `eval_results_latest.json`:

```json
{
  "eval_meta": { "model", "global_num_frames", "max_resolution", ... },
  "results": [
    {
      "case_id": "...",
      "video_path": "...",
      "valid": true/false,
      "score": -1/0/1,
      "triggers": [ { trigger_result }, ... ]
    }
  ],
  "summary": { "total_cases", "valid_cases", "passed", "failed", "avg_score" }
}
```

---

## 关键数据结构

### meta.json (测试用例定义)

```json
{
  "case_id": "physics-1st_data-Urban-0000",
  "viewpoint": "fpv",              // 可选，否则从 case_id/路径推断
  "video_relative_path": "...",    // 相对于 video_root 的路径
  "triggers": [
    {
      "id": "t1",
      "role": "validity",          // "validity" 或 "score"
      "question": "Is the camera moving forward?",
      "expected_answer": "yes",
      "expected_action": "w",      // FPV 光流用，可选
      "sampling_args": {           // 可选
        "num_frames": 16,
        "fps": 2,
        "max_frames_per_request": 4,
        "answer_aggregation": "any_yes"
      },
      "scoring_args": {            // 光流参数，可选
        "num_frame_pairs": 8,
        "pair_gap_frames": 4,
        "flow_model": "farneback"
      }
    }
  ]
}
```

### trigger_result (评估结果单元)

VLM 路径:
```json
{
  "id": "t1",
  "role": "validity",
  "question": "...",
  "expected_answer": "yes",
  "sampling_config": { "num_frames", "max_frames_per_request", "answer_aggregation" },
  "batches": [ { "batch_idx", "frame_indices", "raw_response", "parsed_answer" } ],
  "final_answer": "yes",
  "final_matched": true
}
```

光流路径:
```json
{
  "id": "t1",
  "role": "validity",
  "eval_method": "optical_flow",
  "final_answer": "yes",
  "final_matched": true,
  "details": { "expected_action", "predicted_motion", "motion_energy", "scores", ... }
}
```

---

## 依赖

- `decord`: 视频解码和帧提取
- `Pillow`: 图像缩放和 JPEG 编码
- `openai`: VLM API 调用（兼容 OpenAI 接口的网关）
- `scripts/optical_flow.py`: FPV 光流评估（可选，缺失时回退到 VLM）
