#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage='Usage: bash runs/fid.sh <gpu_id> <sample_folder> [gt_folder]'
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  echo "$usage"
  exit 0
fi
if (( $# < 2 || $# > 3 )) || [[ ${3:-} == --* ]]; then
  echo "$usage" >&2
  exit 1
fi

gpu=$1
samples=$2
reference=()
if [[ -n ${3:-} ]]; then
  reference=(--ref_batch "$3")
elif [[ -n ${REF_TRAIN_NPZ:-} ]]; then
  reference=(--ref_train_npz "$REF_TRAIN_NPZ")
fi

CUDA_VISIBLE_DEVICES="$gpu" exec python eval_fid.py \
  --sample_batch "$samples" --txt_path "${TXT_PATH:-${samples%/}_fid.txt}" "${reference[@]}"
