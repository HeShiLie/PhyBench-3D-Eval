#!/usr/bin/env bash
#
# 批量对 shikewei_data 下各模型的 physics 视频运行 eval_v2 评估
# 只统计 physics 维度的分数
#
# 用法:
#   bash scripts_gaozhe/batch_eval_physics.sh
#   bash scripts_gaozhe/batch_eval_physics.sh genie3 matrix_game_3   # 只跑指定模型

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SCRIPT_DIR"

# ---------- 配置 ----------
API_KEY="JZNLQIi0Wk4yspyiHpuCqoxj"
BASE_URL="http://ai-llm-gateway.amap.com/open_api/v1"
VLM_MODEL="qwen3-vl-plus"
TEST_BANK="./test_suite/physics-v5"
NUM_FRAMES=8
OPTICS_FPS=5
QPM=50
MAX_RESOLUTION=384
OUTPUT_BASE="./results/physics_batch"

# shikewei_data 下有 physics/ 子目录的模型 → video_root = shikewei_data/{model}/physics
# happy_oyster 没有 physics/ 子目录，视频在 outputs/happy_oyster 下
declare -A MODEL_VIDEO_ROOTS=(
    ["genie3"]="./shikewei_data/genie3/physics"
    ["hy1.5_worldplay"]="./shikewei_data/hy1.5_worldplay/physics"
    ["lingbot"]="./shikewei_data/lingbot/physics"
    ["matrix_game_2"]="./shikewei_data/matrix_game_2/physics"
    ["matrix_game_3"]="./shikewei_data/matrix_game_3/physics"
    ["happy_oyster"]="./outputs/happy_oyster"
)

# ---------- 确定要跑的模型列表 ----------
if [ $# -gt 0 ]; then
    MODELS=("$@")
else
    MODELS=("genie3" "hy1.5_worldplay" "lingbot" "matrix_game_2" "matrix_game_3" "happy_oyster")
fi

mkdir -p "$OUTPUT_BASE"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY_FILE="$OUTPUT_BASE/summary_${TIMESTAMP}.txt"

echo "=========================================="
echo " PhyBench Physics 批量评估"
echo " $(date)"
echo "=========================================="
echo ""
echo "模型列表: ${MODELS[*]}"
echo "测试集: $TEST_BANK"
echo "VLM: $VLM_MODEL"
echo "结果目录: $OUTPUT_BASE"
echo ""

# 复制一份到 summary 文件
{
    echo "PhyBench Physics 批量评估 — $(date)"
    echo "VLM: $VLM_MODEL"
    echo "测试集: $TEST_BANK (66 cases)"
    echo "=========================================="
    echo ""
} > "$SUMMARY_FILE"

# ---------- 逐模型评估 ----------
for model in "${MODELS[@]}"; do
    video_root="${MODEL_VIDEO_ROOTS[$model]:-}"
    if [ -z "$video_root" ]; then
        echo "[WARN] 未知模型: $model，跳过"
        echo "[SKIP] $model — 未配置 video_root" >> "$SUMMARY_FILE"
        continue
    fi

    if [ ! -d "$video_root" ]; then
        echo "[WARN] video_root 不存在: $video_root，跳过 $model"
        echo "[SKIP] $model — video_root 不存在: $video_root" >> "$SUMMARY_FILE"
        continue
    fi

    model_output_dir="$OUTPUT_BASE/$model"
    mkdir -p "$model_output_dir"

    echo ""
    echo "=========================================="
    echo " 评估模型: $model"
    echo " video_root: $video_root"
    echo "=========================================="

    python scripts/eval_physics_v2.py \
        --api_key "$API_KEY" \
        --base_url "$BASE_URL" \
        --model "$VLM_MODEL" \
        --test_bank_dir "$TEST_BANK" \
        --video_root "$video_root" \
        --output_dir "$model_output_dir" \
        --num_frames "$NUM_FRAMES" \
        --optics_fps "$OPTICS_FPS" \
        --qpm "$QPM" \
        --max_resolution "$MAX_RESOLUTION" \
        2>&1 | tee "$model_output_dir/eval_log_${TIMESTAMP}.txt"

    # 从最新结果提取摘要
    latest="$model_output_dir/eval_v2_results_latest.json"
    if [ -f "$latest" ]; then
        echo "" >> "$SUMMARY_FILE"
        echo "--- $model ---" >> "$SUMMARY_FILE"
        python3 -c "
import json, sys
with open('$latest') as f:
    data = json.load(f)
s = data.get('summary', {})
print(f\"  评估 cases: {s.get('total_cases', '?')}\")
print(f\"  跳过 cases: {s.get('skipped_cases', 0)}\")
print(f\"  有效 cases: {s.get('valid_cases', '?')}\")
print(f\"  无效 cases: {s.get('invalid_cases', '?')}\")
print(f\"  平均分:     {s.get('avg_score', '?')}\")
by_vp = s.get('by_viewpoint_domain', {})
if by_vp:
    print(f\"  按视角×领域:\")
    for k, info in sorted(by_vp.items()):
        print(f\"    {k}: avg={info['avg_score']:.4f} (n={info['count']})\")
by_domain = s.get('by_domain', {})
for d, info in sorted(by_domain.items()):
    print(f\"  [{d}] avg={info['avg_score']:.4f} (n={info['count']})\")
by_cat = s.get('by_category', {})
for c, info in sorted(by_cat.items()):
    print(f\"    {c}: avg={info['avg_score']:.4f} (n={info['count']})\")
" >> "$SUMMARY_FILE"
    fi

    echo ""
    echo "[OK] $model 评估完成"
done

# ---------- 汇总对比表 ----------
echo "" >> "$SUMMARY_FILE"
echo "==========================================" >> "$SUMMARY_FILE"
echo " 模型对比 (physics avg_score)" >> "$SUMMARY_FILE"
echo "==========================================" >> "$SUMMARY_FILE"

python3 -c "
import json, os

output_base = '$OUTPUT_BASE'
models = '${MODELS[*]}'.split()

def get_vd(s, vp, domain):
    by_vd = s.get('by_viewpoint_domain', {})
    entry = by_vd.get(f'{vp}/{domain}', {})
    return entry.get('avg_score', 0), entry.get('count', 0)

rows = []
for m in models:
    latest = os.path.join(output_base, m, 'eval_v2_results_latest.json')
    if not os.path.exists(latest):
        continue
    with open(latest) as f:
        data = json.load(f)
    s = data.get('summary', {})
    fm_avg, fm_n = get_vd(s, 'fpv', 'mechanics')
    fo_avg, fo_n = get_vd(s, 'fpv', 'optics')
    tm_avg, tm_n = get_vd(s, 'tpv', 'mechanics')
    to_avg, to_n = get_vd(s, 'tpv', 'optics')
    rows.append({
        'model': m,
        'valid': s.get('valid_cases', 0),
        'skip': s.get('skipped_cases', 0),
        'avg': s.get('avg_score', 0),
        'fm_avg': fm_avg, 'fm_n': fm_n,
        'fo_avg': fo_avg, 'fo_n': fo_n,
        'tm_avg': tm_avg, 'tm_n': tm_n,
        'to_avg': to_avg, 'to_n': to_n,
    })

if not rows:
    print('  (无结果)')
else:
    hdr = f\"{'Model':<18} {'Valid':>5} {'Skip':>4} {'Avg':>6} | {'FPV-M':>6}{'(n)':>4} {'FPV-O':>6}{'(n)':>4} | {'TPV-M':>6}{'(n)':>4} {'TPV-O':>6}{'(n)':>4}\"
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        print(f\"{r['model']:<18} {r['valid']:>5} {r['skip']:>4} {r['avg']:>6.3f} | {r['fm_avg']:>6.3f}{r['fm_n']:>4} {r['fo_avg']:>6.3f}{r['fo_n']:>4} | {r['tm_avg']:>6.3f}{r['tm_n']:>4} {r['to_avg']:>6.3f}{r['to_n']:>4}\")
" | tee -a "$SUMMARY_FILE"

echo ""
echo "=========================================="
echo " 全部完成！"
echo " 汇总文件: $SUMMARY_FILE"
echo "=========================================="
