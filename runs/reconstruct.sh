#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source runs/common.sh

usage='Usage: bash runs/reconstruct.sh <gpu_ids> <ckpt_dir> [--max-images N] [key=value ...]'
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  echo "$usage"
  exit 0
fi

(( $# >= 2 )) || die "$usage"
gpu_ids=$1
checkpoint=$2
shift 2

run_fid=$(bool "${RUN_FID:-true}")
ema=$(ema_mode "${EMA:-auto}")
input_dir=${INPUT_DIR:-DATA/imagenet-1k/val}
[[ -d $input_dir ]] || die "Input directory not found: $input_dir"
[[ -d $checkpoint ]] || die "Checkpoint directory not found: $checkpoint"
model=$(basename -- "$checkpoint")
input_dir=$(realpath -- "$input_dir")
checkpoint=$(realpath -- "$checkpoint")
tokenizer=${TOKENIZER_CONFIG:-configs/tokenizer/1d_spatial_pyramid.yaml}
configs=${CONFIGS:-configs/default.yaml,$tokenizer${EXPERIMENT_CONFIG:+,$EXPERIMENT_CONFIG}}

# Forward the options unchanged. Read only what determines the reference images.
selection=custom
overrides=()
for arg in "$@"; do
  case $arg in
    --max-images|--max-images=*) selection=subset ;;
    --*) die "Unknown or managed option: $arg. Use --max-images or key=value." ;;
    *=*) overrides+=("$arg") ;;
  esac
done

if [[ ! -v RECON_DIR ]]; then
  root="outputs/$model"
  if [[ $checkpoint -ef checkpoints/"$model" && $input_dir -ef DATA/imagenet-1k/val &&
        $ema != false && $# == 0 && -z ${CONFIGS:-}${TOKENIZER_CONFIG:-} &&
        ${EXPERIMENT_CONFIG:-configs/experiments/$model.yaml} == "configs/experiments/$model.yaml" ]]; then
    RECON_DIR="$root/reconstruction"
  else
    # Isolate custom checkpoints and subsets, even for identical checkpoint names.
    mkdir -p "$root"
    RECON_DIR=$(mktemp -d "$root/reconstruction-$selection-XXXXXX")
  fi
fi
[[ -n $RECON_DIR ]] || die 'Set RECON_DIR to a dedicated run directory.'
run_dir=$(realpath -m -- "$RECON_DIR")
if [[ $run_dir == / || $PWD == "$run_dir" || $PWD == "$run_dir/"* ]]; then
  die "Set RECON_DIR to a dedicated run directory: $run_dir"
fi
images=$run_dir/recon_images
[[ ! -L $images ]] || die "Reconstruction images must stay inside $run_dir"

overlap() {
  [[ $1 == "$2" || $1 == "${2%/}/"* || $2 == "${1%/}/"* ]]
}
if overlap "$input_dir" "$images"; then
  die "Input and reconstruction directories must be separate."
fi

gt_args=()
if [[ $run_fid == true ]]; then
  fid_gpu=${FID_GPU:-${gpu_ids%%,*}}
  [[ $fid_gpu =~ ^[0-9]+$ ]] || die "Invalid FID_GPU: $fid_gpu"
  if [[ -n ${RFID_REF_DIR:-} ]]; then
    [[ $selection != subset ]] || die "Unset RFID_REF_DIR when scoring a subset."
    reference=$RFID_REF_DIR
    [[ -d $reference ]] || die "rFID reference directory not found: $reference"
  else
    reference=$run_dir/gt_images
    if [[ $selection != subset ]]; then
      resolution=$(config_values image_size "$configs" "${overrides[@]}")
      reference=resources/fid/val_${resolution}_gt_images
    fi
    gt_args=(--gt-dir="$reference")
  fi

  reference=$(realpath -m -- "$reference")
  if overlap "$reference" "$images"; then
    die "Reference and reconstruction directories must be separate."
  fi
  score_file=$(realpath -m -- "${TXT_PATH:-$run_dir/rfid_is.txt}")
  [[ ! -d $score_file ]] || die "Expected a result file: $score_file"
  for directory in "$input_dir" "$images" "$reference"; do
    if overlap "$score_file" "$directory"; then
      die "TXT_PATH must stay outside the input, reference and reconstruction images."
    fi
  done
  require_inception_weights
  mkdir -p -- "$(dirname -- "$score_file")"
fi

echo "Reconstructing $checkpoint on GPU(s) $gpu_ids into $run_dir"
launch "$gpu_ids" no reconstruct_tokenizer.py \
  --weights="$checkpoint" --configs="$configs" --input-dir="$input_dir" --recon-dir="$run_dir" \
  --ema="$ema" --batch-size="${BATCH_SIZE:-50}" --num-workers="${NUM_WORKERS:-4}" "${gt_args[@]}" "$@"

if [[ $run_fid == true ]]; then
  [[ -d $images ]] || die "Reconstruction images not found: $images"
  TXT_PATH=$score_file bash runs/fid.sh "$fid_gpu" "$images" "$reference"
fi
