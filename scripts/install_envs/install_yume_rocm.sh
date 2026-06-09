#!/bin/bash
set -euo pipefail

# =============================================================
# YUME AMD ROCm 环境安装脚本
#
# 基础镜像已有（不要重装）:
#   - torch==2.8.0+rocm7.0.2
#   - flash-attn==2.8.3
#   - vllm (如有)
#
# 本脚本只安装 YUME 的推理依赖。
#
# 用法:
#   conda activate <your_rocm_env>
#   bash scripts/install_envs/install_yume_rocm.sh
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
echo " YUME ROCm Installer"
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
  2>/dev/null || echo "  flash-attn: not importable (will skip flash-attn install)"

echo "  Base image OK."

# =============================================================
# [1] Upgrade pip tooling
# =============================================================
echo "[1] Upgrading pip tooling..."
$PIP_CMD -U pip setuptools wheel ninja

# =============================================================
# [2] Install YUME core dependencies
# =============================================================
echo "[2] Installing YUME core dependencies..."

# IMPORTANT:
# - 不装 torch/torchvision/torchaudio/triton (基础镜像已有 ROCm 版)
# - 不装 flash-attn (基础镜像已有)
# - transformers 钉死 4.x
# - 不装 nvidia-* / bitsandbytes (CUDA only)
# - 不装 gradio 系列 (推理不需要)

$PIP_CMD \
  "accelerate>=1.0.0" \
  "diffusers>=0.32.0,<1.0.0" \
  "transformers>=4.46.0,<5.0.0" \
  "tokenizers>=0.20.0" \
  "peft>=0.13.0" \
  "einops>=0.8.0" \
  "numpy>=1.26.0,<2.0.0" \
  "pillow>=10.0.0" \
  "imageio>=2.30.0" \
  "imageio-ffmpeg>=0.5.0" \
  "omegaconf>=2.3.0" \
  "safetensors>=0.5.0" \
  "huggingface-hub>=0.26.0" \
  "hf-xet>=1.0.0" \
  "sentencepiece>=0.2.0" \
  "loguru>=0.7.0" \
  "scipy>=1.14.0" \
  "opencv-python>=4.10.0" \
  "moviepy==1.0.3" \
  "decord>=0.6.0" \
  "av>=13.0.0" \
  "tqdm>=4.65.0" \
  "easydict>=1.10" \
  "ftfy>=6.0.0" \
  "pandas>=2.0.0" \
  "matplotlib>=3.9.0" \
  "timm>=1.0.0" \
  "pytorch-lightning>=2.0.0" \
  "torchmetrics>=1.5.0" \
  "torchdiffeq>=0.2.0" \
  "wandb>=0.18.0" \
  "tensorboard>=2.14.0" \
  "rich>=14.0.0" \
  "PyYAML>=6.0" \
  "protobuf>=5.0.0" \
  "requests>=2.31.0" \
  "regex>=2024.0.0" \
  "Jinja2>=3.1.0" \
  "packaging>=25.0" \
  "psutil>=5.9.0" \
  "h5py>=3.10.0" \
  "scikit-learn>=1.5.0" \
  "fvcore>=0.1.5" \
  ninja

# =============================================================
# [3] Install bitsandbytes for ROCm (if available)
# =============================================================
echo "[3] Attempting bitsandbytes for ROCm..."
# bitsandbytes has experimental ROCm support since 0.44+
$PIP_CMD "bitsandbytes>=0.44.0" 2>/dev/null || {
  echo "  WARNING: bitsandbytes install failed (ROCm support may be limited)."
  echo "  YUME inference should still work without int8 quantization."
}

# =============================================================
# [4] Verify installation
# =============================================================
echo "[4] Verifying installation..."
python - <<'PY'
import sys
print(f"python: {sys.version}")

import torch
print(f"torch: {torch.__version__} (hip: {torch.version.hip})")
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}")

import diffusers
print(f"diffusers: {diffusers.__version__}")

import transformers
v = transformers.__version__
print(f"transformers: {v}")
assert v.startswith("4."), f"transformers must be 4.x, got {v}"

import einops, peft, imageio, safetensors, omegaconf, timm
print("einops, peft, imageio, safetensors, omegaconf, timm: OK")

import decord, av, scipy, pandas
print("decord, av, scipy, pandas: OK")

try:
    import flash_attn
    print(f"flash-attn: {flash_attn.__version__}")
except ImportError:
    print("flash-attn: not available (may affect performance)")

try:
    import bitsandbytes
    print(f"bitsandbytes: {bitsandbytes.__version__}")
except ImportError:
    print("bitsandbytes: not available (int8 quantization disabled)")

# Check no NVIDIA packages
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
echo " YUME AMD ROCm environment ready!"
echo " torch/flash-attn from base image preserved."
echo "============================================="
