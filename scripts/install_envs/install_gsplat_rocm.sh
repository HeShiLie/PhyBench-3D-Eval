#!/bin/bash
set -euo pipefail

# =============================================================
# gsplat 1.5.3 ROCm Instinct (MI308X / gfx942) 安装脚本
#
# 基于 2026-06-06 首次成功编译的记录复现。
# 源码使用 AMD 官方 PR #957 分支 (HPC-Ken/gsplat)。
#
# 前置条件:
#   - ROCm 7.2+ 已安装 (/opt/rocm)
#   - 基础 conda 环境有 torch 2.8+rocm (如 python3.10)
#   - hipcc 可用
#
# 用法:
#   sudo bash scripts/install_envs/install_gsplat_rocm.sh
#
# 产出:
#   - conda 环境: /opt/conda/envs/gsplat_rocm
#   - gsplat 源码: scripts/3d_viewer/gsplat_src/
# =============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
GSPLAT_SRC="${PROJECT_ROOT}/scripts/3d_viewer/gsplat_src"

ENV_NAME="gsplat_rocm"
BASE_ENV="python3.10"
ENV_PREFIX="/opt/conda/envs/${ENV_NAME}"
BASE_PREFIX="/opt/conda/envs/${BASE_ENV}"
ROCM_HOME="${ROCM_HOME:-/opt/rocm}"

echo "============================================"
echo " gsplat ROCm Instinct 安装"
echo "============================================"
echo "  BASE_ENV:    ${BASE_PREFIX}"
echo "  TARGET_ENV:  ${ENV_PREFIX}"
echo "  GSPLAT_SRC:  ${GSPLAT_SRC}"
echo "  ROCM_HOME:   ${ROCM_HOME}"
echo ""

# ----- Step 1: 克隆 conda 环境 -----
echo "[1/5] 克隆 conda 环境 ${BASE_ENV} → ${ENV_NAME}"

if [ -d "${ENV_PREFIX}" ]; then
    echo "  环境已存在: ${ENV_PREFIX}，跳过克隆"
else
    if [ ! -d "${BASE_PREFIX}" ]; then
        echo "  ERROR: 基础环境不存在: ${BASE_PREFIX}"
        exit 1
    fi
    # conda create --clone 可能因包缓存损坏失败，直接 cp
    echo "  使用 cp -a 克隆（避免 conda clone 的缓存损坏问题）..."
    cp -a "${BASE_PREFIX}" "${ENV_PREFIX}"
    echo "  克隆完成"
fi

PYTHON_BIN="${ENV_PREFIX}/bin/python"
PIP_CMD="${PYTHON_BIN} -m pip"

echo "  Python: $(${PYTHON_BIN} --version 2>&1)"
echo "  PyTorch: $(${PYTHON_BIN} -c 'import torch; print(torch.__version__)' 2>&1)"

# ----- Step 2: 获取 gsplat 源码 (PR #957) -----
echo ""
echo "[2/5] 获取 gsplat 源码 (HPC-Ken/gsplat, AMD ROCm PR #957)"

if [ -d "${GSPLAT_SRC}" ] && [ -f "${GSPLAT_SRC}/setup.py" ]; then
    echo "  源码目录已存在，跳过下载"
else
    rm -rf "${GSPLAT_SRC}"
    mkdir -p "${GSPLAT_SRC}"

    TARBALL="/tmp/gsplat_rocm.tar.gz"
    echo "  下载 HPC-Ken/gsplat tarball..."
    curl -L -o "${TARBALL}" \
        "https://api.github.com/repos/HPC-Ken/gsplat/tarball/main"
    tar xzf "${TARBALL}" -C "${GSPLAT_SRC}" --strip-components=1
    rm -f "${TARBALL}"
    echo "  源码下载完成"
fi

# ----- Step 3: 获取 glm 子模块 -----
echo ""
echo "[3/5] 获取 glm 子模块"

GLM_DIR="${GSPLAT_SRC}/gsplat/cuda/csrc/third_party/glm"

if [ -d "${GLM_DIR}" ] && [ -f "${GLM_DIR}/CMakeLists.txt" ]; then
    echo "  glm 已存在，跳过"
else
    mkdir -p "${GLM_DIR}"
    GLM_TARBALL="/tmp/glm.tar.gz"
    echo "  下载 g-truc/glm..."
    curl -L -o "${GLM_TARBALL}" \
        "https://api.github.com/repos/g-truc/glm/tarball/master"
    tar xzf "${GLM_TARBALL}" -C "${GLM_DIR}" --strip-components=1
    rm -f "${GLM_TARBALL}"
    echo "  glm 下载完成"
fi

# ----- Step 4: 修复 ext.cpp ROCm 编译问题 -----
echo ""
echo "[4/5] 修复 ext.cpp (mcmc_perturb_positions ROCm 条件编译)"

EXT_CPP="${GSPLAT_SRC}/gsplat/cuda/ext.cpp"

if [ ! -f "${EXT_CPP}" ]; then
    echo "  ERROR: ${EXT_CPP} 不存在"
    exit 1
fi

# mcmc_perturb_positions 在 ROCm instinct 端未实现，需要条件编译跳过
# 注意：必须改 gsplat/cuda/ext.cpp，不能只改 gsplat/hip/ext.cpp，
# 因为 torch 的 hipify 会从 cuda/ext.cpp 重新生成覆盖 hip/ext.cpp
if grep -q '#if GSPLAT_BUILD_3DGS && !defined(USE_ROCM)' "${EXT_CPP}"; then
    echo "  已修复，跳过"
else
    echo "  应用 USE_ROCM 条件编译补丁..."
    # 找到 mcmc_perturb_positions 相关的 #if GSPLAT_BUILD_3DGS 并加条件
    # 这个替换比较精确：只改包含 mcmc_perturb_positions 的那个 block
    ${PYTHON_BIN} -c "
import re
with open('${EXT_CPP}', 'r') as f:
    content = f.read()

# 匹配: #if GSPLAT_BUILD_3DGS 后面紧跟着 mcmc 相关的 block
# 策略: 找到包含 mcmc_perturb_positions 注册的那个 #if GSPLAT_BUILD_3DGS
# 向上找到它所在的 #if block
lines = content.split('\n')
patched = False
for i, line in enumerate(lines):
    if 'mcmc_perturb_positions' in line:
        # 向上找最近的 #if GSPLAT_BUILD_3DGS
        for j in range(i, -1, -1):
            if '#if GSPLAT_BUILD_3DGS' in lines[j] and '!defined(USE_ROCM)' not in lines[j]:
                lines[j] = lines[j].replace('#if GSPLAT_BUILD_3DGS', '#if GSPLAT_BUILD_3DGS && !defined(USE_ROCM)')
                patched = True
                print(f'  Patched line {j+1}: {lines[j].strip()}')
                break
        if patched:
            break

if patched:
    with open('${EXT_CPP}', 'w') as f:
        f.write('\n'.join(lines))
    print('  补丁应用成功')
else:
    print('  WARNING: 未找到需要修补的位置，可能源码结构已变化')
    print('  如编译失败，请手动检查 ext.cpp 中 mcmc_perturb_positions 的条件编译')
"
fi

# ----- Step 5: 编译安装 gsplat -----
echo ""
echo "[5/5] 编译安装 gsplat (ROCm Instinct)"
echo "  GSPLAT_BACKEND=rocm_instinct"
echo "  ROCM_HOME=${ROCM_HOME}"
echo "  这一步可能需要 5-15 分钟..."

cd "${GSPLAT_SRC}"

# 关键编译参数说明:
# --no-build-isolation: 必须！否则 pip 会在隔离环境里下 CUDA 版 torch，导致找 CUDA_HOME 报错
# python -m pip: 必须用 python -m pip 而不是 pip，因为 cp -a 克隆的环境 pip shebang 指向原环境
GSPLAT_BACKEND=rocm_instinct ROCM_HOME="${ROCM_HOME}" \
    ${PIP_CMD} install --no-build-isolation -e .

echo ""
echo "============================================"
echo " 安装完成！"
echo "============================================"
echo ""
echo "验证:"
echo "  ${PYTHON_BIN} -c \"import gsplat; print('gsplat', gsplat.__version__)\""
echo ""
echo "启动 3D Viewer (GPU 模式):"
echo "  GSPLAT_BACKEND=rocm_instinct ROCR_VISIBLE_DEVICES=7 \\"
echo "    ${PYTHON_BIN} scripts/3d_viewer/app.py \\"
echo "    --ply /path/to/scene.ply \\"
echo "    --gpu --gpu-device cuda:0 --port 7860"
echo ""
echo "注意:"
echo "  - ROCR_VISIBLE_DEVICES=N 选择 GPU 卡号（AMD 用 ROCR 不是 CUDA_VISIBLE_DEVICES）"
echo "  - --gpu-device 固定 cuda:0（ROCR 限制后的逻辑设备号）"
echo "  - 3M 高斯加载约需 22GB VRAM，1280x720 渲染额外 5-10GB"
