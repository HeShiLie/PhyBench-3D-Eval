#!/bin/bash
# ==============================================================================
# YUME 单样本推理脚本
#
# 用法:
#   bash run_yume.sh \
#     --image /path/to/first_frame.png \
#     --action /path/to/action_easy.json \
#     --prompt "A ball rolling scene." \
#     --output ./outputs/yume/Phy00001 \
#     --perspective fpv            # fpv 或 tpv
#
# 示例:
#   bash run_yume.sh \
#     --image test_suite/FPV/Phy00001/Phy00001.png \
#     --action test_suite/FPV/Phy00001/action_easy.json \
#     --prompt "A ball rolling on the ground." \
#     --output ./outputs/yume/Phy00001 \
#     --perspective fpv
# ==============================================================================

set -e

# ===== 默认参数 =====
IMAGE_PATH=""
ACTION_JSON=""
PROMPT=""
OUTPUT_DIR="./outputs/yume"
PERSPECTIVE="fpv"   # fpv or tpv
SEED=42
NUM_EULER_TIMESTEPS=4   # 4=fast, 50=high quality
MASTER_PORT=29725

# ===== 模型路径（可通过环境变量覆盖） =====
YUME_ROOT="${YUME_ROOT:-/mnt/xlab-nas-wm/shikewei.skw/amap_proj/YUME}"
# 默认使用当前环境的 python（适配 ROCm），如需 kewei 的 CUDA 环境可手动指定
PYTHON_BIN="${YUME_PYTHON:-$(which python)}"

# ===== 解析命令行参数 =====
while [[ $# -gt 0 ]]; do
    case $1 in
        --image) IMAGE_PATH="$2"; shift 2 ;;
        --action) ACTION_JSON="$2"; shift 2 ;;
        --prompt) PROMPT="$2"; shift 2 ;;
        --output) OUTPUT_DIR="$2"; shift 2 ;;
        --perspective) PERSPECTIVE="$2"; shift 2 ;;
        --num_euler_timesteps) NUM_EULER_TIMESTEPS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --master_port) MASTER_PORT="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ===== 参数校验 =====
if [ -z "$IMAGE_PATH" ] || [ -z "$ACTION_JSON" ]; then
    echo "ERROR: --image and --action are required."
    echo "Usage: bash run_yume.sh --image <path> --action <path> [--prompt <text>] [--output <dir>] [--perspective fpv|tpv]"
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

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# ===== 将所有路径转为绝对路径（因为后面要 cd 到 YUME_ROOT） =====
IMAGE_PATH=$(realpath "$IMAGE_PATH")
ACTION_JSON=$(realpath "$ACTION_JSON")
OUTPUT_DIR=$(realpath -m "$OUTPUT_DIR")

# ===== 准备工作目录 =====
WORK_DIR="${OUTPUT_DIR}/_work"
mkdir -p "$WORK_DIR"
mkdir -p "$OUTPUT_DIR"

# ===== 准备首帧图片目录（jpg_dir） =====
JPG_DIR="${WORK_DIR}/input_jpg"
mkdir -p "$JPG_DIR"
cp "$IMAGE_PATH" "${JPG_DIR}/scene.jpg"
echo "Prepared first frame -> ${JPG_DIR}/scene.jpg"

# ===== 转换 action -> caption.txt =====
CAPTION_PATH="${WORK_DIR}/caption.txt"
PERSP_ARG="fpv"
if [ "$PERSPECTIVE" == "tpv" ]; then
    PERSP_ARG="tpv"
fi

python3 "${SCRIPT_DIR}/convert_action_yume.py" \
    "$ACTION_JSON" \
    "$CAPTION_PATH" \
    --perspective "$PERSP_ARG"

echo "Generated caption.txt:"
cat "$CAPTION_PATH"
echo ""

# ===== 环境变量 =====
export TOKENIZERS_PARALLELISM=false
# 绕过 xformers 对 flash-attn 版本的严格检查 (<=2.8.0 vs 基础镜像 2.8.3)
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export MASTER_ADDR=localhost
export MASTER_PORT=$MASTER_PORT
export WORLD_SIZE=1
export RANK=0
export LOCAL_RANK=0

echo "=============================================="
echo "  YUME Inference"
echo "=============================================="
echo "  Image:       $IMAGE_PATH"
echo "  Action:      $ACTION_JSON"
echo "  Prompt:      $PROMPT"
echo "  Perspective: $PERSPECTIVE"
echo "  Output:      $OUTPUT_DIR"
echo "  Timesteps:   $NUM_EULER_TIMESTEPS"
echo "  GPU:         $CUDA_VISIBLE_DEVICES"
echo "=============================================="

# ===== 设置 PYTHONPATH（YUME 代码内 import wan23/fastvideo/hyvideo 等模块） =====
export PYTHONPATH="${YUME_ROOT}:${PYTHONPATH:-}"

# ===== 构建推理命令 =====
CMD=(
    "$PYTHON_BIN"
    "${YUME_ROOT}/fastvideo/sample/sample_5b.py"
    --seed "$SEED"
    --gradient_checkpointing
    --train_batch_size=1
    --max_sample_steps=600000
    --mixed_precision=bf16
    --allow_tf32
    --video_output_dir "$OUTPUT_DIR"
    --caption_path "$CAPTION_PATH"
    --num_euler_timesteps "$NUM_EULER_TIMESTEPS"
    --rand_num_img 0.6
    --jpg_dir "$JPG_DIR"
)

# 如果有 prompt，传入
if [ -n "$PROMPT" ]; then
    CMD+=(--prompt "$PROMPT")
fi

# ===== 运行推理 =====
cd "$YUME_ROOT"
"${CMD[@]}"

echo ""
echo "Done! Output saved to: $OUTPUT_DIR"
