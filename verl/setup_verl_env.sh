#!/usr/bin/env bash

set -euo pipefail

echo "========================================"
echo "  verl environment setup"
echo "========================================"

# ----------------------------------------
# 0. Basic checks
# ----------------------------------------

echo
echo "[0/7] Checking Python / PyTorch environment..."

python --version

python - <<'PY'
import sys

assert sys.version_info[:2] == (3, 10), \
    f"Expected Python 3.10, got {sys.version}"

try:
    import torch
except ImportError:
    raise RuntimeError("PyTorch is not installed.")

print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)

assert torch.__version__.startswith("2.6.0"), \
    f"Expected torch 2.6.0, got {torch.__version__}"

assert torch.version.cuda == "12.4", \
    f"Expected PyTorch CUDA 12.4, got {torch.version.cuda}"

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY


# ----------------------------------------
# 1. Build tools
# ----------------------------------------

echo
echo "[1/7] Installing build tools..."

python -m pip install --upgrade \
    pip \
    "setuptools<81" \
    wheel \
    packaging \
    ninja


# ----------------------------------------
# 2. Main pinned dependencies
# ----------------------------------------

echo
echo "[2/7] Installing pinned verl dependencies..."

python -m pip install \
    "numpy==1.26.4" \
    "transformers==4.51.3" \
    "peft==0.15.2" \
    "accelerate==1.6.0" \
    "datasets==3.5.0" \
    "pandas==2.2.3" \
    "pyarrow==19.0.1" \
    "torchdata==0.11.0" \
    "tensordict==0.6.2" \
    "hydra-core==1.3.2" \
    "liger-kernel==0.5.10" \
    "math-verify==0.7.0" \
    "latex2sympy2_extended==1.10.1"


# ----------------------------------------
# 3. setup.py required packages
# ----------------------------------------

echo
echo "[3/7] Installing additional verl requirements..."

python -m pip install \
    codetiming \
    dill \
    pybind11 \
    pylatexenc \
    wandb \
    packaging


# ----------------------------------------
# 4. Ray + vLLM
# ----------------------------------------

echo
echo "[4/7] Installing Ray and vLLM..."

python -m pip install \
    "ray[default,cgraph]==2.45.0"

python -m pip install \
    "vllm==0.8.5"


# ----------------------------------------
# 5. FlashAttention
# ----------------------------------------

echo
echo "[5/7] Installing FlashAttention..."

if [[ -z "${FLASH_ATTN_WHL:-}" ]]; then

    echo
    echo "FLASH_ATTN_WHL is not set."
    echo
    echo "Please install the precompiled FlashAttention 2.7.4.post1 wheel manually:"
    echo
    echo '  export FLASH_ATTN_WHL=/path/to/flash_attn-2.7.4.post1-....whl'
    echo '  python -m pip install "$FLASH_ATTN_WHL" --no-deps'
    echo

else

    echo "Using wheel:"
    echo "$FLASH_ATTN_WHL"

    python -m pip install \
        "$FLASH_ATTN_WHL" \
        --no-deps

fi


# ----------------------------------------
# 6. SwanLab + verl
# ----------------------------------------

echo
echo "[6/7] Installing SwanLab..."

python -m pip install swanlab


echo
echo "Installing local verl source in editable mode..."

python -m pip install \
    -e . \
    --no-deps


# ----------------------------------------
# 7. Verification
# ----------------------------------------

echo
echo "[7/7] Verifying environment..."

python -m pip check || true

python - <<'PY'

import importlib
import importlib.metadata as md

packages = [
    "torch",
    "torchvision",
    "torchaudio",
    "vllm",
    "transformers",
    "peft",
    "ray",
    "torchdata",
    "tensordict",
    "numpy",
    "accelerate",
    "datasets",
    "pandas",
    "pyarrow",
    "hydra-core",
    "liger-kernel",
    "math-verify",
    "latex2sympy2-extended",
    "swanlab",
    "verl",
]

print()
print("=" * 60)
print("Installed package versions")
print("=" * 60)

for pkg in packages:
    try:
        print(f"{pkg:25s} {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg:25s} NOT INSTALLED")

print()

import torch

print("Torch CUDA build :", torch.version.cuda)
print("CUDA available   :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU              :", torch.cuda.get_device_name(0))

PY


echo
echo "========================================"
echo "  Setup completed"
echo "========================================"
