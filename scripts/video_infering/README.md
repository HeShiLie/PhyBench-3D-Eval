# Video Inference Scripts

针对 HY-WorldPlay、Matrix-Game-3、YUME 三个模型的单样本视频推理脚本。

## 目录结构

```
scripts/video_infering/
├── README.md                        # 本文件
├── run_worldplay.sh                 # HY-WorldPlay 推理脚本
├── run_matrix_game.sh               # Matrix-Game-3 推理脚本
├── run_yume.sh                      # YUME 推理脚本
├── convert_action_worldplay.py      # action json -> pose string
├── convert_action_yume.py           # action json -> caption.txt
└── convert_action_matrix_game.py    # action json -> keyboard/mouse condition
```

## 环境要求

| 模型 | Conda 环境 | GPU 需求 | 关键依赖 |
|------|-----------|----------|---------|
| HY-WorldPlay | `worldplay` | 4 GPU | torch>=2.6, diffusers==0.35, transformers==4.56 |
| Matrix-Game-3 | 自行配置 | 7~8 GPU | torch==2.10, diffusers>=0.36, transformers==4.57, flash-attn |
| YUME | `yume` | 1 GPU | torch==2.5+cu121, diffusers==0.32, flash-attn==2.7 |

## 输入格式

所有脚本统一接收以下输入：

- **首帧图片**: PNG/JPG 格式的首帧（如 `test_suite/FPV/Phy00001/Phy00001.png`）
- **Action JSON**: 逐帧按键列表（如 `test_suite/FPV/Phy00001/action_easy.json`）
- **Text Prompt**: 场景描述文本（可选）

Action JSON 格式：
```json
{
  "actions": [
    {"action_id": 0, "keys": ["w"]},
    {"action_id": 1, "keys": ["w"]},
    {"action_id": 2, "keys": ["d"]},
    ...
  ]
}
```

支持的按键: `w`(前进), `s`(后退), `a`(左平移), `d`(右平移), `j`(视角右转), `l`(视角左转)

## 使用方法

### HY-WorldPlay

```bash
bash scripts/video_infering/run_worldplay.sh \
    --image test_suite/FPV/Phy00001/Phy00001.png \
    --action test_suite/FPV/Phy00001/action_easy.json \
    --prompt "I am a car moving forward." \
    --output ./outputs/worldplay/Phy00001 \
    --perspective fpv \
    --num_gpus 1

# test_suite/physics/1st_data/Landscape/0000
bash scripts/video_infering/run_worldplay.sh \
    --image test_suite/physics/1st_data/Landscape/0000/0000.png \
    --action test_suite/physics/1st_data/Landscape/0000/action_easy.json \
    --prompt "I am driving a truck in First Person View." \
    --output ./outputs/worldplay/physics/1st_data/Landscape/0000.mp4 \
    --perspective fpv \
    --num_gpus 1

# test_suite/physics/1st_data/Urban/0000
bash scripts/video_infering/run_worldplay.sh \
    --image test_suite/physics/1st_data/Urban/0000/0000.png \
    --action test_suite/physics/1st_data/Urban/0000/action_easy.json \
    --prompt "I am driving a truck in First Person View." \
    --output ./outputs/worldplay/physics/1st_data/Urban/0000.mp4 \
    --perspective fpv \
    --num_gpus 1

# test_suite/physics/3rd_data/Landscape/0000
bash scripts/video_infering/run_worldplay.sh \
    --image test_suite/physics-v1/3rd_data/Landscape/0000/0000.png \
    --action test_suite/physics-v1/3rd_data/Landscape/0000/action_easy.json \
    --prompt "I control the truck." \
    --output ./outputs/worldplay/physics/3rd_data/Landscape/0000.mp4 \
    --perspective tpv \
    --num_gpus 1
```

### Matrix-Game-3

```bash
bash scripts/video_infering/run_matrix_game.sh \
    --image test_suite/FPV/Phy00001/Phy00001.png \
    --action test_suite/FPV/Phy00001/action_easy.json \
    --prompt "I am a car moving forward." \
    --output ./outputs/matrix_game/Phy00001 \
    --perspective fpv \
    --num_gpus 1
```

### YUME

```bash
bash scripts/video_infering/run_yume.sh \
    --image test_suite/FPV/Phy00001/Phy00001.png \
    --action test_suite/FPV/Phy00001/action_easy.json \
    --prompt "I am a car moving forward." \
    --output ./outputs/yume/Phy00001 \
    --perspective fpv

bash scripts/video_infering/run_yume.sh \
    --image test_suite/physics/1st_data/Landscape/0000/0000.png \
    --action test_suite/physics/3rd_data/Landscape/0000/action_easy.json \
    --prompt "I am a car moving forward." \
    --output ./outputs/yume/physics/1st_data/Urban/0000.mp4 \
    --perspective fpv
```

## 第一人称 / 第三人称切换

通过 `--perspective` 参数控制：
- `fpv` - 第一人称视角 (First-Person View)
- `tpv` - 第三人称视角 (Third-Person View)

各模型实现方式不同：

| 模型 | 实现方式 |
|------|---------|
| HY-WorldPlay | 内部 `tps` 参数控制 pose 转换逻辑 |
| Matrix-Game-3 | 通过 prompt 文本描述视角（自动在 prompt 前附加 "First/Third-person view"） |
| YUME | 通过 caption 前缀 "First/Third-person perspective" 控制 |

## 环境变量覆盖

如果模型路径不同，可通过环境变量覆盖默认值：

```bash
# HY-WorldPlay
export WORLDPLAY_ROOT=/path/to/HY-WorldPlay
export WORLDPLAY_MODEL_PATH=/path/to/ckpts/HunyuanVideo-1.5
export WORLDPLAY_ACTION_CKPT=/path/to/action_model.safetensors
export WORLDPLAY_CONDA_ENV=/path/to/conda/envs/worldplay

# Matrix-Game-3
export MATRIX_GAME_ROOT=/path/to/Matrix-Game-3
export MATRIX_GAME_CKPT=Matrix-Game-3.0

# YUME
export YUME_ROOT=/path/to/YUME
export YUME_PYTHON=/path/to/conda/envs/yume/bin/python
```

## Action 转换详情

### HY-WorldPlay (convert_action_worldplay.py)
- 合并连续相同按键为段
- 每段帧数 ÷ 4 = latent duration
- Padding 使总 latent 数能被 4 整除
- 输出 pose string（如 `w-75,left-76`）+ video_length

### YUME (convert_action_yume.py)
- 按 33 帧一 chunk 分组
- 取每 chunk 主导动作生成一行 caption
- Caption 包含视角 + 移动描述 + 相机旋转描述

### Matrix-Game-3 (convert_action_matrix_game.py)
- 每帧转为 keyboard condition (6维 one-hot) + mouse condition (2维 float)
- 输出 condition JSON 供参考
