#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source runs/common.sh

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  cat <<'EOF'
Usage: TOKENIZER_CKPT=dir bash runs/ar_gen.sh ar.safetensors [--class-id N] [--num-samples N] [key=value ...]
A class ID saves grid.png (16 images by default). Otherwise generate 50,000 balanced images and score gFID/IS.
Use GPU_IDS, BATCH_SIZE and OUTPUT_DIR to choose devices, per-GPU batch size and output directory.
EOF
  exit 0
fi

if [[ ${1:-} == *.safetensors && $1 != --* ]]; then
  CKPT=$1
  shift
fi
[[ ${CKPT:-} == *.safetensors && -f $CKPT ]] || die "Supply an existing AR .safetensors file."
: "${TOKENIZER_CKPT:?set TOKENIZER_CKPT to the tokenizer checkpoint directory}"
[[ -d $TOKENIZER_CKPT ]] || die "Tokenizer directory not found: $TOKENIZER_CKPT"

ids=${GPU_IDS:-0}
precision=${MIXED_PRECISION:-bf16}
configs="configs/default.yaml,configs/ar/_defaults.yaml,configs/ar/${AR_SIZE:-base}.yaml"
configs+=",${TOKENIZER_CONFIG:-configs/tokenizer/1d_spatial_pyramid.yaml}${EXPERIMENT_CONFIG:+,$EXPERIMENT_CONFIG}"
configs=${CONFIGS:-$configs}
quantizer_ema=$(ema_mode "${QUANTIZER_EMA:-auto}")
decoder_ema=$(ema_mode "${DECODER_EMA:-auto}")

options=()
if [[ -v NUM_SAMPLES ]]; then options+=("--num-samples=$NUM_SAMPLES"); fi
overrides=("seed=${SEED:-42}" "precision=$precision")
if [[ -v CFG ]]; then overrides+=("cfg=$CFG"); fi
if [[ -v AR_AUX_SAMPLING_WEIGHT ]]; then overrides+=("ar_aux_sampling_weight=$AR_AUX_SAMPLING_WEIGHT"); fi

# Only the class changes the launch mode. Python handles counts and validates the arguments.
class_id=
if [[ ${1:-} == -- ]]; then shift; fi
while (( $# )); do
  case $1 in
    --class-id) class_id=${2:?missing class ID}; shift ;;
    --class-id=*) class_id=${1#*=}; : "${class_id:?missing class ID}" ;;
    --num-samples) options+=("$1" "${2:?missing sample count}"); shift ;;
    --num-samples=*) options+=("$1") ;;
    --*) die "Unknown launcher option: $1" ;;
    *=*) overrides+=("$1") ;;
    *) die "Expected a key=value override, got: $1" ;;
  esac
  shift
done

if [[ -n $class_id ]]; then
  options+=("--class-id=$class_id")
  batch=${BATCH_SIZE:-16}
  run_fid=$(bool "${RUN_FID:-false}")
  [[ $run_fid == false ]] || die "--class-id saves only grid.png; use all-class generation for FID."
else
  batch=${BATCH_SIZE:-50}
  run_fid=$(bool "${RUN_FID:-true}")
fi

if [[ -z ${OUTPUT_DIR:-} || ( $run_fid == true && -z ${REF_TRAIN_NPZ:-} ) ]]; then
  settings=$(config_values cfg,eval_fid_ref_path "$configs" "${overrides[@]}")
  mapfile -t values <<< "$settings"
  cfg=${values[0]}
  REF_TRAIN_NPZ=${REF_TRAIN_NPZ:-${values[1]:-}}
fi
if [[ -z ${OUTPUT_DIR:-} ]]; then
  model=$(basename "$(dirname "$CKPT")")
  weights=$(basename "$CKPT" .safetensors)
  root="outputs/$model/generation"
  if [[ $weights != generator_ema ]]; then root+="/$weights"; fi
  OUTPUT_DIR="$root/${class_id:+class$class_id-}cfg$cfg"
fi
target=$(realpath -m -- "$OUTPUT_DIR")
[[ $target != / && "$PWD/" != "$target/"* && "/$OUTPUT_DIR/" != */../* ]] || die "Choose a dedicated output directory."
if [[ -n $class_id && ( -e $OUTPUT_DIR/grid.png || -L $OUTPUT_DIR/grid.png ) ]]; then
  die "Grid already exists: $OUTPUT_DIR/grid.png"
fi
if [[ $run_fid == true ]]; then
  fid_gpu=${FID_GPU:-${ids%%,*}}
  [[ $fid_gpu =~ ^[0-9]+$ ]] || die "Invalid FID_GPU: $fid_gpu"
  [[ -f $REF_TRAIN_NPZ ]] || die "FID reference statistics not found: $REF_TRAIN_NPZ"
  require_inception_weights
fi

launch "$ids" "$precision" sample_ar.py \
  --configs="$configs" --ar-ckpt="$CKPT" --tokenizer-ckpt="$TOKENIZER_CKPT" \
  --quantizer-ema="$quantizer_ema" --decoder-ema="$decoder_ema" \
  --batch-size="$batch" --output-dir="$OUTPUT_DIR" "${options[@]}" "${overrides[@]}"

if [[ $run_fid == true ]]; then
  REF_TRAIN_NPZ="$REF_TRAIN_NPZ" TXT_PATH="${TXT_PATH:-$OUTPUT_DIR/gfid_is.txt}" \
    bash runs/fid.sh "$fid_gpu" "$OUTPUT_DIR/samples"
fi
