#!/bin/bash
# ==============================================================================
# HY-WorldPlay 单样本推理脚本
#
# 用法:
#   bash run_worldplay.sh \
#     --image /path/to/first_frame.png \
#     --action /path/to/action_easy.json \
#     --prompt "A scene description" \
#     --output /path/to/output_dir \
#     --perspective fpv            # fpv 或 tpv
#     --num_gpus 4
#
# 示例:
#   bash run_worldplay.sh \
#     --image test_suite/FPV/Phy00001/Phy00001.png \
#     --action test_suite/FPV/Phy00001/action_easy.json \
#     --prompt "A ball rolling on the ground." \
#     --output ./outputs/worldplay/Phy00001 \
#     --perspective fpv
# ==============================================================================

set -e

# ===== 默认参数 =====
IMAGE_PATH=""
ACTION_JSON=""
PROMPT="A scene from the provided image."
OUTPUT_DIR="./outputs/worldplay"
PERSPECTIVE="fpv"   # fpv or tpv
NUM_GPUS=4
SEED=1

# ===== 模型路径（可通过环境变量覆盖） =====
WORLDPLAY_ROOT="${WORLDPLAY_ROOT:-/mnt/xlab-nas-wm/shikewei.skw/benchmark/model/HY-WorldPlay}"
MODEL_PATH="${WORLDPLAY_MODEL_PATH:-/mnt/xlab-nas-wm/shikewei.skw/amap_proj/HY-WorldPlay/ckpts/HunyuanVideo-1.5}"
ACTION_CKPT="${WORLDPLAY_ACTION_CKPT:-/mnt/xlab-nas-wm/shikewei.skw/amap_proj/HY-WorldPlay/ckpts/HY-WorldPlay/ar_distilled_action_model/diffusion_pytorch_model.safetensors}"
CONDA_ENV="${WORLDPLAY_CONDA_ENV:-/opt/conda/envs/python3.10}"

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
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ===== 参数校验 =====
if [ -z "$IMAGE_PATH" ] || [ -z "$ACTION_JSON" ]; then
    echo "ERROR: --image and --action are required."
    echo "Usage: bash run_worldplay.sh --image <path> --action <path> [--prompt <text>] [--output <dir>] [--perspective fpv|tpv]"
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

# ===== 激活环境 =====
if [ -f "${CONDA_ENV}/bin/activate" ]; then
    source "${CONDA_ENV}/bin/activate"
fi

# 绕过 xformers 对 flash-attn 版本的严格检查 (<=2.8.0 vs 基础镜像 2.8.3)
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=${WORLDPLAY_ROOT}:$PYTHONPATH

TORCHRUN=$(which torchrun 2>/dev/null || echo "${CONDA_ENV}/bin/torchrun")

# ===== 转换 action JSON -> pose string + video_length =====
echo "Converting action JSON to pose string..."
CONVERT_OUTPUT=$(python3 "${SCRIPT_DIR}/convert_action_worldplay.py" "$ACTION_JSON")
POSE_STRING=$(echo "$CONVERT_OUTPUT" | head -1)
VIDEO_LENGTH=$(echo "$CONVERT_OUTPUT" | tail -1)

echo "  Pose string: $POSE_STRING"
echo "  Video length: $VIDEO_LENGTH frames"

# ===== 推理参数 =====
RESOLUTION="480p"
WIDTH=832
HEIGHT=480
NUM_INFERENCE_STEPS=4

mkdir -p "$OUTPUT_DIR"

echo "=============================================="
echo "  HY-WorldPlay Inference"
echo "=============================================="
echo "  Image:       $IMAGE_PATH"
echo "  Action:      $ACTION_JSON"
echo "  Prompt:      $PROMPT"
echo "  Perspective: $PERSPECTIVE"
echo "  Output:      $OUTPUT_DIR"
echo "  GPUs:        $NUM_GPUS"
echo "=============================================="

# ===== 运行推理 =====
$TORCHRUN --nproc_per_node=$NUM_GPUS ${WORLDPLAY_ROOT}/hyvideo/generate.py \
    --prompt "$PROMPT" \
    --image_path "$IMAGE_PATH" \
    --resolution $RESOLUTION \
    --aspect_ratio "16:9" \
    --video_length $VIDEO_LENGTH \
    --seed $SEED \
    --rewrite false \
    --sr false \
    --pose "$POSE_STRING" \
    --output_path "$OUTPUT_DIR" \
    --model_path "$MODEL_PATH" \
    --action_ckpt "$ACTION_CKPT" \
    --few_step true \
    --num_inference_steps $NUM_INFERENCE_STEPS \
    --model_type 'ar' \
    --use_vae_parallel false \
    --use_sageattn false \
    --use_fp8_gemm false \
    --transformer_resident_ar_rollout true \
    --width $WIDTH \
    --height $HEIGHT

echo ""
echo "Done! Output saved to: $OUTPUT_DIR"
