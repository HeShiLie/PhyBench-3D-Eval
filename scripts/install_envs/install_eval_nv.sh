#!/bin/bash
# Install conda env for eval_physics_v2.py (NVIDIA GPU)
# Dependencies: decord, Pillow, openai, numpy, opencv-python
#
# Usage:
#   bash scripts/install_envs/install_eval_nv.sh
#   conda activate phybench_eval

set -e

ENV_NAME="phybench_eval"
PYTHON_VERSION="3.10"

echo "=== Creating conda env: ${ENV_NAME} (python ${PYTHON_VERSION}) ==="
conda create -n "${ENV_NAME}" python="${PYTHON_VERSION}" -y

echo "=== Installing pip packages ==="
conda run -n "${ENV_NAME}" pip install \
    numpy \
    Pillow \
    openai \
    opencv-python-headless \
    decord

echo ""
echo "=== Done ==="
echo "Activate with:  conda activate ${ENV_NAME}"
echo "Test with:      conda run -n ${ENV_NAME} python -c \"import decord, PIL, openai, cv2; print('OK')\""
