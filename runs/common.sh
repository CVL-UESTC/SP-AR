#!/usr/bin/env bash
# Shared by the four launchers, from the repository root.
die() { echo "$*" >&2; exit 1; }

require_inception_weights() {
  local weights=resources/fid/weights-inception-2015-12-05-6726825d.pth
  [[ -f $weights && -s $weights ]] || die "Missing or empty Inception weights: $weights"
}

bool() {
  case "${1,,}" in
    true|1|yes|y|on) echo true ;;
    false|0|no|n|off) echo false ;;
    *) die "Expected true or false, got: $1" ;;
  esac
}

ema_mode() {
  if [[ ${1,,} == auto ]]; then echo auto; else bool "$1"; fi
}

# Read only the settings needed to choose output paths and FID references.
config_values() {
  python -c '
import sys
from sp_ar.utils import load_model_config
config = load_model_config(sys.argv[2], sys.argv[3:])
for key in sys.argv[1].split(","):
    print(config.get(key, ""))
' "$@"
}

launch() {
  local ids=$1 precision=$2 gpu
  shift 2
  [[ $ids =~ ^[0-9]+(,[0-9]+)*$ ]] || die "Invalid GPU list: $ids"
  local -a gpus args
  local -A seen=()
  IFS=, read -ra gpus <<< "$ids"
  for gpu in "${gpus[@]}"; do
    [[ ! -v seen[$gpu] ]] || die "Repeated GPU: $gpu"
    seen[$gpu]=1
  done
  args=(--num_processes="${#gpus[@]}" --mixed_precision="$precision")
  if (( ${#gpus[@]} > 1 )); then args+=(--multi_gpu); fi
  CUDA_VISIBLE_DEVICES="$ids" accelerate launch "${args[@]}" "$@"
}

launch_training() {
  local entry=$1 name=$2 recipe=$3 ids=${GPU_IDS:-0}
  shift 3
  if (( $# )) && [[ $1 != *=* && $1 != --* ]]; then
    ids=$1
    shift
  fi

  local configs="configs/default.yaml,configs/ar/_defaults.yaml,configs/ar/${AR_SIZE:-base}.yaml"
  configs+=",${TOKENIZER_CONFIG:-configs/tokenizer/1d_spatial_pyramid.yaml},$recipe"
  configs+=",${EXPERIMENT_CONFIG:-configs/experiments/SPAR-B-256.yaml}"
  configs=${CONFIGS:-$configs}

  local stamp log
  stamp="$(date +%Y%m%d_%H%M%S)_$$"
  log=${LOG_PATH:-train-log/logs/train/${name}_$stamp.log}
  export EXPERIMENT_SAVE_DIR=${EXPERIMENT_SAVE_DIR:-train-log/experiments/$name/$stamp}
  export WANDB_MODE=${WANDB_MODE:-offline} SWANLAB_MODE=${SWANLAB_MODE:-offline}
  mkdir -p "$(dirname "$log")"
  echo "===== $name on GPU(s) $ids ====="
  echo "Configs: $configs"
  echo "Save dir: $EXPERIMENT_SAVE_DIR"
  echo "Log path: $log"
  launch "$ids" bf16 "$entry" --configs="$configs" wandb_name="$name" "$@" 2>&1 | tee -a "$log"
}
