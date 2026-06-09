#!/bin/bash
# ==============================================================================
# Matrix-Game-3 单样本推理脚本
#
# 用法:
#   bash run_matrix_game.sh \
#     --image /path/to/first_frame.png \
#     --action /path/to/action_easy.json \
#     --prompt "A colorful animated cityscape scene." \
#     --output ./outputs/matrix_game/Phy00001 \
#     --perspective fpv            # fpv 或 tpv (通过 prompt 控制)
#     --num_gpus 7
#
# 示例:
#   bash run_matrix_game.sh \
#     --image test_suite/FPV/Phy00001/Phy00001.png \
#     --action test_suite/FPV/Phy00001/action_easy.json \
#     --prompt "A ball rolling on the ground in first-person view." \
#     --output ./outputs/matrix_game/Phy00001
#
# 注意:
#   Matrix-Game-3 的 1/3 人称通过 prompt 文本控制，建议在 prompt 中
#   加入 "first-person view" 或 "third-person view" 描述。
#   interactive 模式下通过 action json 自动转换 keyboard/mouse condition。
# ==============================================================================

set -e

# ===== 默认参数 =====
IMAGE_PATH=""
ACTION_JSON=""
PROMPT=""
OUTPUT_DIR="./outputs/matrix_game"
PERSPECTIVE="fpv"   # fpv or tpv - 会自动附加到 prompt
NUM_GPUS=7
SEED=42
NUM_ITERATIONS=12
NUM_INFERENCE_STEPS=3
USE_ASYNC_VAE=true

# ===== 模型路径（可通过环境变量覆盖） =====
MATRIX_GAME_ROOT="${MATRIX_GAME_ROOT:-/mnt/xlab-nas-wm/shikewei.skw/benchmark/model/Matrix-Game/Matrix-Game-3}"
CKPT_DIR="${MATRIX_GAME_CKPT:-/mnt/xlab-nas-wm/shikewei.skw/amap_proj/Matrix-Game/Matrix-Game-3/Matrix-Game-3.0}"

# ===== 解析命令行参数 =====
while [[ $# -gt 0 ]]; do
    case $1 in
        --image) IMAGE_PATH="$2"; shift 2 ;;
        --action) ACTION_JSON="$2"; shift 2 ;;
        --prompt) PROMPT="$2"; shift 2 ;;
        --output) OUTPUT_DIR="$2"; shift 2 ;;
        --perspective) PERSPECTIVE="$2"; shift 2 ;;
        --num_gpus) NUM_GPUS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --num_iterations) NUM_ITERATIONS="$2"; shift 2 ;;
        --num_inference_steps) NUM_INFERENCE_STEPS="$2"; shift 2 ;;
        --no_async_vae) USE_ASYNC_VAE=false; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ===== 参数校验 =====
if [ -z "$IMAGE_PATH" ] || [ -z "$ACTION_JSON" ]; then
    echo "ERROR: --image and --action are required."
    echo "Usage: bash run_matrix_game.sh --image <path> --action <path> [--prompt <text>] [--output <dir>] [--perspective fpv|tpv]"
    exit 1
fi

if [ ! -f "$IMAGE_PATH" ]; then
    echo "ERROR: Image not found: $IMAGE_PATH"
    exit 1
fi

if [ ! -f "$ACTION_JSON" ]; then
    echo "ERROR: Action JSON not found: $ACTION_JSON"
    exit 1
fi

# ===== 自动补全 prompt =====
if [ -z "$PROMPT" ]; then
    if [ "$PERSPECTIVE" == "tpv" ]; then
        PROMPT="A third-person view scene from the provided image."
    else
        PROMPT="A first-person view scene from the provided image."
    fi
else
    # 如果用户提供了 prompt，自动附加视角信息（如果 prompt 中没有）
    if ! echo "$PROMPT" | grep -qi "person"; then
        if [ "$PERSPECTIVE" == "tpv" ]; then
            PROMPT="Third-person view. ${PROMPT}"
        else
            PROMPT="First-person view. ${PROMPT}"
        fi
    fi
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# 绕过 xformers 对 flash-attn 版本的严格检查 (<=2.8.0 vs 基础镜像 2.8.3)
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1

# ===== 将所有路径转为绝对路径（因为后面要 cd 到 MATRIX_GAME_ROOT） =====
IMAGE_PATH=$(realpath "$IMAGE_PATH")
ACTION_JSON=$(realpath "$ACTION_JSON")
OUTPUT_DIR=$(realpath -m "$OUTPUT_DIR")

# ===== 转换 action -> condition json (供参考/未来扩展) =====
CONDITION_JSON="${OUTPUT_DIR}/condition.json"
mkdir -p "$OUTPUT_DIR"
python3 "${SCRIPT_DIR}/convert_action_matrix_game.py" "$ACTION_JSON" "$CONDITION_JSON"
echo "Action condition saved to: $CONDITION_JSON"

# ===== 设置 GPU 数量和推理模式 =====
# 单 GPU 时：禁用 async_vae、FSDP、sequence parallel
if [ $NUM_GPUS -le 1 ]; then
    echo "[INFO] Single GPU mode: disabling async_vae, FSDP, sequence parallel"
    USE_ASYNC_VAE=false
    CURRENT_GPU_NUM=1
    ULYSSES_SIZE=1
    USE_FSDP=false
elif [ $NUM_GPUS -le 2 ] && [ "$USE_ASYNC_VAE" = true ]; then
    # 2 GPU + async VAE: 1个给DiT, 1个给VAE worker，不能开FSDP
    CURRENT_GPU_NUM=$NUM_GPUS
    ULYSSES_SIZE=1
    USE_FSDP=false
else
    CURRENT_GPU_NUM=$NUM_GPUS
    if [ "$USE_ASYNC_VAE" = true ]; then
        # async VAE 占 1 GPU，剩余的做 sequence parallel
        ULYSSES_SIZE=$((CURRENT_GPU_NUM - 1))
    else
        ULYSSES_SIZE=$CURRENT_GPU_NUM
    fi
    USE_FSDP=true
fi

echo "=============================================="
echo "  Matrix-Game-3 Inference"
echo "=============================================="
echo "  Image:       $IMAGE_PATH"
echo "  Action:      $ACTION_JSON"
echo "  Prompt:      $PROMPT"
echo "  Perspective: $PERSPECTIVE"
echo "  Output:      $OUTPUT_DIR"
echo "  GPUs:        $CURRENT_GPU_NUM"
echo "  Ulysses:     $ULYSSES_SIZE"
echo "  FSDP:        $USE_FSDP"
echo "  Iterations:  $NUM_ITERATIONS"
echo "  Async VAE:   $USE_ASYNC_VAE"
echo "=============================================="

# ===== 运行推理 =====
cd "$MATRIX_GAME_ROOT"

ARGS=(
    --size 704*1280
    --ckpt_dir "${CKPT_DIR}"
    --output_dir "$OUTPUT_DIR"
    --use_int8
    --num_iterations $NUM_ITERATIONS
    --num_inference_steps $NUM_INFERENCE_STEPS
    --image "$IMAGE_PATH"
    --prompt "$PROMPT"
    --save_name "generated_video"
    --seed $SEED
    --interactive
    --compile_vae
    --lightvae_pruning_rate 0.5
    --vae_type mg_lightvae
    --ulysses_size $ULYSSES_SIZE
)

# FSDP 只在多 GPU 时启用
if [ "$USE_FSDP" = true ]; then
    ARGS+=(--dit_fsdp --t5_fsdp)
fi

# Flash Attention 版本：优先 FA3，fallback 到 FA2
ARGS+=(--fa_version 3)

# Async VAE 只在多 GPU 时启用
if [ "$USE_ASYNC_VAE" = true ]; then
    ARGS+=(--use_async_vae --async_vae_warmup_iters 1)
fi

torchrun --nproc_per_node=$CURRENT_GPU_NUM \
    "${MATRIX_GAME_ROOT}/generate.py" \
    "${ARGS[@]}"

echo ""
echo "Done! Output saved to: $OUTPUT_DIR"
