#!/bin/bash
set -euo pipefail

# =============================================================
# HY-WorldPlay AMD ROCm 环境安装脚本
#
# 基础镜像已有（不要重装）:
#   - torch==2.8.0+rocm7.0.2
#   - flash-attn==2.8.3
#   - vllm (如有)
#
# 本脚本只安装 HY-WorldPlay 的推理依赖。
#
# 用法:
#   conda activate <your_rocm_env>
#   bash scripts/install_envs/install_worldplay_rocm.sh
# =============================================================

# =========================
# [Helper] Detect pip install command
# =========================
detect_pip_command() {
  local target_prefix="${CONDA_PREFIX:-/opt/conda/envs/python3.10}"
  local target_lib="${target_prefix}/lib"

  PYTHON_BIN="$(which python)"
  echo "  [python] resolved: ${PYTHON_BIN}"

  if [ "$(id -u)" -eq 0 ]; then
    PIP_CMD="${PYTHON_BIN} -m pip install --no-user --no-cache-dir"
    echo "  [pip] Running as root, installing directly."
  elif [ -w "$target_lib" ]; then
    PIP_CMD="${PYTHON_BIN} -m pip install --no-user --no-cache-dir"
    echo "  [pip] conda env is writable, installing directly."
  elif command -v sudo &>/dev/null; then
    PIP_CMD="sudo -E ${PYTHON_BIN} -m pip install --no-cache-dir"
    echo "  [pip] conda env is read-only, using sudo."
  else
    echo "ERROR: conda env at ${target_prefix} is not writable and sudo is unavailable."
    exit 1
  fi

  export PIP_CMD
  export PYTHON_BIN
}

# =========================
# [Helper] Setup cache dirs
# =========================
setup_cache_dirs() {
  local nas_base="/mnt/xlab-nas-wm/gaozhe.gz"
  if [ -d "$nas_base" ]; then
    echo "  [cache] NAS detected, setting cache dirs."
    export TMPDIR="${nas_base}/tmp"
    export XDG_CACHE_HOME="${nas_base}/xdg_cache"
    export HF_HOME="${nas_base}/hf_home"
    export TORCH_HOME="${nas_base}/torch_cache"
    mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"
  fi
}

# =========================
# Main
# =========================
export PYTHONNOUSERSITE=1
export PIP_NO_CACHE_DIR=1

setup_cache_dirs
detect_pip_command

echo "=============================="
echo " HY-WorldPlay ROCm Installer"
echo "=============================="
echo "Python:  $(python -V 2>&1)"
echo "Pip:     $(python -m pip --version 2>&1)"
echo "CONDA_PREFIX=${CONDA_PREFIX:-<none>}"
echo "=============================="

# =============================================================
# [0] Verify base image packages
# =============================================================
echo "[0] Verifying base image (torch ROCm)..."
python -c "
import torch
v = torch.__version__
print(f'  torch: {v}')
assert 'rocm' in v.lower() or (torch.version.hip is not None), \
    f'torch is not ROCm build! ({v})'
print(f'  hip: {torch.version.hip}')
print(f'  GPU available: {torch.cuda.is_available()}')
" || { echo "ERROR: ROCm torch not found!"; exit 1; }

python -c "import flash_attn; print(f'  flash-attn: {flash_attn.__version__}')" \
  2>/dev/null || echo "  flash-attn: not importable (non-fatal for WorldPlay)"

echo "  Base image OK."

# =============================================================
# [1] Upgrade pip tooling
# =============================================================
echo "[1] Upgrading pip tooling..."
$PIP_CMD -U pip setuptools wheel

# =============================================================
# [2] Install HY-WorldPlay dependencies
# =============================================================
echo "[2] Installing HY-WorldPlay dependencies..."

# IMPORTANT:
# - 不装 torch/torchvision/torchaudio (基础镜像已有 ROCm 版)
# - transformers 钉死 4.x (不能装 5.x)
# - 不装 nvidia-* 系列包

$PIP_CMD \
  "tqdm>=4.65.0" \
  "peft>=0.13.0" \
  "openai>=2.0.0" \
  "einops>=0.8.0" \
  "loguru>=0.7.0" \
  "numpy>=1.26.0,<2.0.0" \
  "pillow>=10.0.0" \
  "imageio>=2.30.0" \
  "imageio-ffmpeg>=0.5.0" \
  "omegaconf>=2.3.0" \
  "diffusers>=0.35.0,<1.0.0" \
  "safetensors>=0.4.0" \
  "qwen-vl-utils>=0.0.8" \
  "huggingface-hub>=0.25.0" \
  "huggingface_hub[cli]" \
  "transformers[accelerate,tiktoken]>=4.51.0,<5.0.0" \
  ninja \
  pandas \
  scipy \
  protobuf \
  "moviepy==1.0.3" \
  cloudpickle \
  ftfy \
  modelscope

# =============================================================
# [3] Verify installation
# =============================================================
echo "[3] Verifying installation..."
python - <<'PY'
import sys
print(f"python: {sys.version}")

import torch
print(f"torch: {torch.__version__} (hip: {torch.version.hip})")

import diffusers
print(f"diffusers: {diffusers.__version__}")

import transformers
v = transformers.__version__
print(f"transformers: {v}")
assert v.startswith("4."), f"transformers must be 4.x, got {v}"

import einops, peft, imageio, safetensors, omegaconf
print("einops, peft, imageio, safetensors, omegaconf: OK")

# Check no NVIDIA packages leaked in
import importlib
nvidia_pkgs = ["nvidia_cublas_cu12", "nvidia_nccl_cu12", "nvidia_cudnn_cu12"]
found = [p for p in nvidia_pkgs if importlib.util.find_spec(p)]
if found:
    print(f"WARNING: NVIDIA packages found: {found}")
else:
    print("No NVIDIA packages: OK (clean AMD env)")

print("\nAll checks passed!")
PY

echo ""
echo "============================================="
echo " HY-WorldPlay AMD ROCm environment ready!"
echo " torch/flash-attn from base image preserved."
echo "============================================="
