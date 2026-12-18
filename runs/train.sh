#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source runs/common.sh

usage() {
  cat <<'EOF'
Usage: bash runs/train.sh [gpu_ids] [key=value ...]

To resume, use the original recipe and GPU count with a full joint checkpoint.
  bash runs/train.sh 0,1 resume_ckpt_path=/path/to/joint/checkpoint

See "Training" in README.md for the three joint training recipes.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi

launch_training train.py "${RUN_NAME:-SP-AR-Joint}" \
  "${TRAIN_CONFIG:-configs/train/tokenizer_ar_joint.yaml}" "$@"
