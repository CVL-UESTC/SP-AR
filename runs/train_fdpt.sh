#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source runs/common.sh

usage() {
  cat <<'EOF'
Usage: bash runs/train_fdpt.sh [gpu_ids] [key=value ...]

Set JOINT_CKPT to a checkpoint from your joint training run.
  bash runs/train_fdpt.sh 0,1 fdpt_init_ckpt_path="$JOINT_CKPT/generator_ema.safetensors" fdpt_tokenizer_ckpt_path="$JOINT_CKPT"

See "Training" in README.md for the three FDPT recipes.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi

launch_training train_ar_fdpt.py "${RUN_NAME:-SP-AR-FDPT}" \
  "configs/train/ar_fdpt.yaml" "$@"
