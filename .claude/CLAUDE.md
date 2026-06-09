# PhyBench — 物理世界模型视频生成评估

## 项目目标

评估视频世界模型（world models）生成的视频是否符合物理规律。通过设计测试用例（trigger 协议），对多个生成模型输出的视频进行自动化物理正确性评分。

## 目录结构

```
.
├── test_suite/              # 测试用例库（考题）
│   ├── physics-v0 ~ v4/    # 迭代版本，当前主力: v4
│   │   ├── 1st_data/       # 第一人称视角 (FPV)
│   │   └── 3rd_data/       # 第三人称视角 (TPV)
│   └── 【废弃】/            # 历史废弃用例
├── outputs/                 # 各模型生成的视频
│   ├── happy_oyster/        # Happy-Oyster 模型输出
│   ├── worldplay/           # HY-WorldPlay 模型输出
│   ├── matrix_game/         # Matrix-Game-3 模型输出
│   └── yume/                # YUME 模型输出
├── results/                 # 评估结果 JSON（带时间戳）
├── data/                    # 原始数据（如 Happy-Oyster 原始输出）
├── scripts/                 # 核心脚本
│   ├── eval_physics_v1.py   # 主评估脚本（VLM + 光流双路径）
│   ├── optical_flow.py      # FPV 光流动作跟随评估模块
│   ├── video_infering/      # 各模型的推理脚本和 action 转换
│   └── install_envs/        # 环境安装脚本（ROCm）
├── scripts_gaozhe/          # gaozhe 的辅助脚本
│   ├── generate_meta_jsons.py   # 批量生成 meta.json
│   ├── generate_action_easy.py  # 批量生成 action_easy.json
│   ├── batchify_change_filenames.py
│   └── split_test2_cases.py
├── docs_gaozhe/             # gaozhe 的工作文档
└── test_video/              # 调试用测试视频
```

## 核心工作流

```
test_suite (考题: first_frame + action + metadata)
    → video_infering (各模型推理生成视频)
    → outputs/ (生成的 mp4)
    → eval_physics_v1.py (VLM/光流评估)
    → results/ (评分 JSON)
```

## 测试用例格式

每个 case 目录包含:
- `first_frame.png` — 首帧图片
- `action.json` / `action_easy.json` — 逐帧按键动作
- `metadata.json` — 用例配置（含 triggers、prompt、视角等）

metadata.json 中的 `triggers` 定义评分协议:
- `role: "validity"` — 前置有效性检查（不过则 score=-1）
- `role: "score"` — 物理正确性评分

## 评估模型

VLM 评估通过 OpenAI 兼容接口调用（当前使用 qwen3-vl-plus），网关地址: `http://ai-llm-gateway.amap.com/open_api/v1`

## 常用命令

### 评估单个 case
```bash
python scripts/eval_physics_v1.py \
    --api_key "JZNLQIi0Wk4yspyiHpuCqoxj" \
    --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
    --model "qwen3-vl-plus" \
    --test_bank_dir ./test_suite/physics-v4 \
    --video_root ./outputs/happy_oyster \
    --output_dir ./results \
    --num_frames 8 \
    --case_id physics-1st_data-Urban-0000
```

### 批量生成 meta.json
```bash
python scripts_gaozhe/generate_meta_jsons.py --dry-run  # 预览
python scripts_gaozhe/generate_meta_jsons.py            # 执行
```

### 视频推理（以 WorldPlay 为例）
```bash
bash scripts/video_infering/run_worldplay.sh \
    --image test_suite/physics-v4/1st_data/Urban/0000/first_frame.png \
    --action test_suite/physics-v4/1st_data/Urban/0000/action.json \
    --prompt "I am driving a truck in First Person View." \
    --output ./outputs/worldplay/physics/1st_data/Urban/0000.mp4 \
    --perspective fpv --num_gpus 1
```

## 协作约定

- 用户的需求文档放在 `docs_gaozhe/for_claude_code/` 下的 md 文件中，新会话时应主动去该目录查看待办需求

### CLAUDE.md 维护原则

- **用户主导**：不主动修改 CLAUDE.md，除非用户明确要求
- **应放入的内容**：项目结构、构建/测试命令、编码约定、命名规则、协作流程、每次会话都需要的稳定信息
- **不应放入的内容**：临时任务状态（用 TodoWrite）、用户个人偏好和反馈（用 Memory）、代码本身能推断的信息、频繁变化的内容
- **保持精简**：每次会话全量加载，信息密度比长度重要
- **保持准确**：发现内容与代码实际状态不一致时，应提醒用户更新

## 关键约定

- test_suite 版本当前主力是 **physics-v4**（56 个 case，含 1st/3rd × Urban/Landscape/Indoor）
- v4 的配置文件叫 `metadata.json`（不是 `meta.json`），eval 脚本通过 rglob 匹配
- case_id 命名规则: `physics-{1st|3rd}_data-{Scene}-{四位数字}`
- outputs 下的视频路径需与 metadata.json 中的 `video_relative_path` 对应
- 支持的动作按键: w(前进) s(后退) a(左平移) d(右平移) j(视角右转) l(视角左转)

## 依赖

- Python: decord, Pillow, openai, numpy, opencv-python
- 模型推理需要各自独立的 conda 环境（见 scripts/install_envs/）
