#!/usr/bin/env bash
# Create the SP-AR environment with the CUDA 12.8 PyTorch wheels.
# Usage: bash runs/setup_env.sh [env_name [python_version]]
set -euo pipefail

ENV_NAME=${1:-sp-ar}
PY_VER=${2:-3.12}

# Locate conda.sh (PATH or CONDA_ROOT).
_CONDA_SH=""
if command -v conda >/dev/null 2>&1; then
    _CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
else
    for _root in "${CONDA_ROOT:-}" "$HOME/miniconda3" "$HOME/anaconda3" \
                 "/opt/conda" "/opt/miniconda3" "/opt/anaconda3"; do
        if [ -n "$_root" ] && [ -f "${_root}/etc/profile.d/conda.sh" ]; then
            _CONDA_SH="${_root}/etc/profile.d/conda.sh"; break
        fi
    done
fi
if [ -z "${_CONDA_SH}" ] || [ ! -f "${_CONDA_SH}" ]; then
    echo "[setup_env] ERROR: could not locate conda.sh. Set CONDA_ROOT=/path/to/miniconda3 and retry." >&2
    exit 1
fi
echo "[setup_env] sourcing ${_CONDA_SH}"
# Third-party conda activation hooks can reference unset optional variables.
set +u
source "${_CONDA_SH}"
set -u
conda_safe() {
    set +u
    conda "$@"
    set -u
}

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[setup_env] Conda env '${ENV_NAME}' already exists. Select a new environment name." >&2
    exit 1
fi

conda_safe create -y -n "${ENV_NAME}" -c conda-forge --override-channels "python=${PY_VER}" pip
conda_safe activate "${ENV_NAME}"
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
python -m pip install -r "$(dirname "$(readlink -f "$0")")/../requirements.txt"
echo
echo "[setup_env] sanity check:"
python - <<'PY'
import torch, torchvision, accelerate, safetensors, omegaconf, einops
import numpy, scipy, torchmetrics, tqdm, PIL, requests, yaml, wandb, swanlab, psutil
import thop, torch_fidelity, timm, huggingface_hub
print(f"  torch        {torch.__version__}  (cuda={torch.version.cuda})")
print(f"  torchvision  {torchvision.__version__}")
print(f"  accelerate   {accelerate.__version__}")
print(f"  wandb        {wandb.__version__}")
print(f"  swanlab      {swanlab.__version__}")
print(f"  psutil       {psutil.__version__}")
print(f"  torchmetrics {torchmetrics.__version__}")
print(f"  numpy        {numpy.__version__}")
print(f"  scipy        {scipy.__version__}")
print(f"  thop         present")
print(f"  torch-fidelity {torch_fidelity.__version__}")
print(f"  timm         {timm.__version__}")
print(f"  huggingface-hub {huggingface_hub.__version__}")
print(f"  CUDA available {torch.cuda.is_available()}")
PY
python -m pip check

echo
echo "[setup_env] done. Activate with:"
echo "    conda activate ${ENV_NAME}"
