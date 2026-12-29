<h1 align="center"><a href="https://nuanbaobao.github.io/SP-AR/">Learning Spatial-Pyramid Visual Representations for Autoregressive Image Generation</a></h1>

<p align="center">
  <strong>ICLR 2027</strong><br>
  <a href="https://openreview.net/profile?id=~Jinhua_Zhang1">Jinhua&nbsp;Zhang</a><sup>1</sup>,
  <a href="https://openreview.net/profile?id=~Leheng_Zhang2">Leheng&nbsp;Zhang</a><sup>1</sup>,
  <a href="https://openreview.net/profile?id=~Wei_Long7">Wei&nbsp;Long</a><sup>1</sup>,
  <a href="https://openreview.net/profile?id=~Zihong_Zhang2">Zihong&nbsp;Zhang</a><sup>1</sup>,
  <a href="https://openreview.net/profile?id=~Xinchun_Ji2">Xinchun&nbsp;Ji</a><sup>2</sup>,
  <a href="https://openreview.net/profile?id=~Xun_Jiang1">Xun&nbsp;Jiang</a><sup>3</sup>,
  <a href="https://openreview.net/profile?id=~Shuhang_Gu3">Shuhang&nbsp;Gu</a><sup>1*</sup><br>
  <sup>1</sup>&nbsp;University of Electronic Science and Technology of China &ensp;
  <sup>2</sup>&nbsp;Chinese&nbsp;Academy&nbsp;of&nbsp;Sciences &ensp;
  <sup>3</sup>&nbsp;Tongji&nbsp;University<br>
  <sup>*</sup>&nbsp;Corresponding author.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.30465"><img alt="arXiv 2612.30465" src="https://img.shields.io/badge/arXiv-2612.30465-B31B1B?logo=arxiv&amp;logoColor=white"></a>
  <a href="https://github.com/CVL-UESTC/SP-AR"><img alt="GitHub — Code" src="https://img.shields.io/badge/GitHub-Code-24292F?logo=github&amp;logoColor=white"></a>
  <a href="https://huggingface.co/CVLUESTC/SP-AR"><img alt="Hugging Face — Models" src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface"></a>
  <a href="https://openreview.net/forum?id=o6IsUtKlgQ"><img alt="OpenReview — Paper" src="https://img.shields.io/badge/OpenReview-Paper-8C1B13"></a>
  <a href="https://nuanbaobao.github.io/SP-AR/"><img alt="SP-AR project page" src="https://img.shields.io/badge/Project-Page-6A9F26"></a>
  <a href="https://nuanbaobao.github.io/SP-AR/#video"><img alt="Video — 4:30" src="https://img.shields.io/badge/Video-4%3A30-E53935?logo=youtube&amp;logoColor=white"></a>
</p>

SP-AR generates an image by sampling 16 global tokens one at a time, then generating all tokens in each local pyramid level in parallel.

<p align="center">
  <a href="https://nuanbaobao.github.io/SP-AR/#video"><img src="assets/SP-AR-Loop.gif" width="900" alt="SP-AR generates a red fox by sampling global tokens sequentially and regional tokens in parallel at each level of the spatial pyramid."></a><br>
  <a href="https://nuanbaobao.github.io/SP-AR/#video">▶ Watch the paper presentation (4:30)</a>
</p>

<details open>
<summary>Method overview</summary>

<p align="center">
  <a href="assets/motivation.pdf"><img src="assets/motivation.png" width="900" alt="The tokenizer encodes an image into a spatial pyramid. The AR predicts global tokens first, then local levels for coarse-to-fine reconstruction."></a>
</p>

</details>

## ⚙️ 1. Installation

Run the examples in Bash from the repository root. The setup script requires Conda, Git, and a CUDA 12.8-compatible NVIDIA driver. It installs the [LTH14](https://github.com/LTH14/torch-fidelity) fork of `torch-fidelity` pinned in `requirements.txt`.

```bash
bash runs/setup_env.sh
conda activate sp-ar
```

## 📦 2. Data and downloads

The [single-class demo](#single-class-demo) only needs one model. You can skip ImageNet and the training and evaluation resources.

Download and verify [all three models](https://huggingface.co/CVLUESTC/SP-AR/tree/main/checkpoints).

```bash
hf download CVLUESTC/SP-AR \
  --include "checkpoints/*/*.safetensors" \
  --local-dir .
(cd checkpoints && sha256sum -c SHA256SUMS)
```

Download the [training and evaluation resources](https://huggingface.co/CVLUESTC/SP-AR/tree/main/resources). Joint training and reconstruction also require VGG16 from PyTorch. See [sources and licenses](resources/SOURCES.md).

```bash
hf download CVLUESTC/SP-AR \
  --include "resources/*/*" \
  --local-dir .
curl -fL --retry 3 \
  https://download.pytorch.org/models/vgg16-397923af.pth \
  -o resources/lpips/vgg16-397923af.pth
(cd resources && sha256sum -c SHA256SUMS)
```

For ImageNet-1K, place training and validation images in one subdirectory per class as shown below.

<details>
<summary><strong>Repository layout</strong></summary>

```text
SP-AR/
├── train.py                             # Jointly train the tokenizer and AR
├── train_ar_fdpt.py                     # Fine-tune the AR with a frozen tokenizer
├── sample_ar.py                         # Generate a class grid or class-balanced samples
├── reconstruct_tokenizer.py             # Reconstruct images and report LPIPS, PSNR and SSIM
├── eval_fid.py                          # Score saved images with gFID or rFID and Inception Score
├── benchmark_generation.py              # Measure AR sampling and decoding speed on one GPU
├── sp_ar/
│   ├── encoder.py                       # Image encoder, vector quantizer and codebook
│   ├── decoder.py                       # Decode quantized tokens into image patches
│   ├── model_ar.py                      # Sample global tokens sequentially and each local level in parallel
│   ├── basic.py                         # Shared Transformer blocks and rotary embeddings
│   ├── spatial_pyramid_masks.py         # Attention masks for the encoder, decoder and AR
│   └── utils.py                         # Merge configs and derive patch and token counts
├── fdpt/
│   ├── replay.py                        # Replay sampled tokens for straight-through decoding
│   ├── repr_models.py                   # Extract differentiable Inception features
│   ├── queue.py                         # Track feature statistics across training batches
│   └── losses.py                        # Compute the Fréchet distance training loss
├── configs/
│   ├── experiments/                     # Settings for the three released models
│   └── train/                           # Joint training and FDPT hyperparameters
├── runs/
│   ├── setup_env.sh                     # Create the Conda environment
│   ├── common.sh                        # Shared GPU selection and Accelerate launch settings
│   ├── train.sh                         # Joint training
│   ├── train_fdpt.sh                    # FDPT fine-tuning
│   ├── ar_gen.sh                        # Single-class demo or class-balanced generation
│   ├── reconstruct.sh                   # Reconstruction and reference image caching
│   ├── fid.sh                           # Score saved images
│   └── sync_tracking.py                 # Replay locally saved training logs
├── checkpoints/                         # 9 released weights
│   ├── SPAR-B-256/
│   │   ├── encoder_ema.safetensors
│   │   ├── decoder_ema.safetensors
│   │   └── generator_ema.safetensors
│   ├── SPAR-L-256/                      # same three filenames
│   └── SPAR-B-512/                      # same three filenames
├── DATA/imagenet-1k/
│   ├── train/<synset>/*.JPEG            # 1,000 classes, 1,281,167 images
│   └── val/<synset>/*.JPEG              # 1,000 classes, 50,000 images
└── resources/                           # 5 bundled resources + 1 from PyTorch
    ├── fid/
    │   ├── jit_in256_stats.npz
    │   ├── jit_in512_stats.npz
    │   └── weights-inception-2015-12-05-6726825d.pth
    ├── lpips/
    │   ├── vgg.pth
    │   └── vgg16-397923af.pth           # download from PyTorch
    ├── timm/vit_large_patch14_dinov2.lvd142m/
    │   └── model.safetensors
    └── licenses/                        # 3 license files
```

</details>

## 🗂️ 3. Checkpoints and results

Class-conditional ImageNet results from the paper. Select a model to view its weights. Tokenizer parameters are shown as encoder + decoder. Lower FID and higher IS are better.

| Model |  Tokenizer | Tokens | rFID ↓ | AR | Gen. rounds | W/O CFG · gFID ↓ / IS ↑ | W/ CFG · gFID ↓ / IS ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [SP-AR-B-256](https://huggingface.co/CVLUESTC/SP-AR/tree/main/checkpoints/SPAR-B-256) | 88M + 88M | 240 | 1.58 | 114M | 16 + 3 | 2.78 / 178.2 | 1.59 / 254.4 |
| [SP-AR-L-256](https://huggingface.co/CVLUESTC/SP-AR/tree/main/checkpoints/SPAR-L-256) | 88M + 308M | 240 | 1.34 | 691M | 16 + 3 | 1.96 / 232.9 | 1.21 / 283.1 |
| [SP-AR-B-512](https://huggingface.co/CVLUESTC/SP-AR/tree/main/checkpoints/SPAR-B-512) | 88M + 88M | 496 | 2.46 | 98M | 16 + 4 | 3.10 / 165.9 | 1.71 / 258.2 |

<p align="center">
  <a href="assets/sample_512.pdf"><img src="assets/sample_512.jpg" width="900" alt="Examples generated by SP-AR at 512 × 512, including animals and landscapes"></a>
</p>

### Single-class demo

If you skipped the full download, fetch and verify just the three weights for SP-AR-B-256.

```bash
hf download CVLUESTC/SP-AR \
  --include "checkpoints/SPAR-B-256/*.safetensors" \
  --local-dir .
(
  cd checkpoints &&
    grep 'SPAR-B-256/' SHA256SUMS | sha256sum -c -
)
```

Generate 16 images of ImageNet class 980 on GPU 0. The grid is saved to `outputs/SPAR-B-256/generation/class980-cfg2.0/grid.png`.

```bash
model=SPAR-B-256  # or SPAR-L-256 / SPAR-B-512
ar_size=base      # xlarge for SPAR-L-256
ckpt="checkpoints/$model"
cfg=2.0
class_id=980

GPU_IDS=0 AR_SIZE="$ar_size" \
  EXPERIMENT_CONFIG="configs/experiments/$model.yaml" \
  TOKENIZER_CKPT="$ckpt" \
  bash runs/ar_gen.sh \
    "$ckpt/generator_ema.safetensors" \
    --class-id "$class_id" \
    "cfg=$cfg" --num-samples 16
```

## 📊 4. Evaluation

Both launchers check for Inception weights in `resources/fid/` before a scored run. Set `RUN_FID=false` to skip FID and IS.

### Generation (gFID and IS)

Generate 50,000 images (50 per class) with 25 images per GPU per batch. Each run saves `samples/` and `gfid_is.txt` in `outputs/<model>/generation/cfg<scale>/`. Set `OUTPUT_DIR` to a fresh directory to repeat a run.

For all three models, use `cfg=0 topK=900 topP=0.96` to reproduce the results without CFG. The runs with CFG use no top-k or top-p filtering.

SP-AR-B-512 also uses internal guidance (`ar_aux_sampling_weight`). Set it to `2.0` without CFG and keep the default `1.6` with CFG.

```bash
score() {
  local model="$1" ar_size="$2" cfg="$3"
  shift 3
  local ckpt="checkpoints/$model"
  GPU_IDS=0,1,2,3,4,5,6,7 BATCH_SIZE=25 \
    TOKENIZER_CKPT="$ckpt" AR_SIZE="$ar_size" \
    EXPERIMENT_CONFIG="configs/experiments/$model.yaml" \
    bash runs/ar_gen.sh \
      "$ckpt/generator_ema.safetensors" \
      cfg="$cfg" "$@"
}

# Without classifier-free guidance
score SPAR-B-256 base   0 topK=900 topP=0.96
score SPAR-L-256 xlarge 0 topK=900 topP=0.96
score SPAR-B-512 base   0 topK=900 topP=0.96 \
  ar_aux_sampling_weight=2.0

# With classifier-free guidance
score SPAR-B-256 base   1.5
score SPAR-L-256 xlarge 1.5
score SPAR-B-512 base   1.6
```

### Reconstruction (rFID)

Reconstruct 50 images per GPU (400 per batch). Results go to `outputs/<model>/reconstruction/`. The first run caches reference PNGs in `resources/fid/val_<resolution>_gt_images/`.

```bash
for model in SPAR-B-256 SPAR-L-256 SPAR-B-512; do
  BATCH_SIZE=50 EMA=true \
    EXPERIMENT_CONFIG="configs/experiments/$model.yaml" \
    bash runs/reconstruct.sh 0,1,2,3,4,5,6,7 \
      "checkpoints/$model"
done
```

### Generation speed

This quick benchmark uses random weights on one GPU, so no checkpoint download is needed. By default, it warms up once and uses the median time of three batches of 16 images to estimate throughput and 50K runtime. The paper times a full run of 50,000 class-balanced samples.

```bash
for model in SPAR-B-256 SPAR-L-256 SPAR-B-512; do
  CUDA_VISIBLE_DEVICES=0 \
    python benchmark_generation.py --model "$model"
done
```

## 🚀 5. Joint training and FDPT

After joint training, we apply Fréchet Distributional Post-Training (FDPT) following [FDPT-AR](https://github.com/CVL-UESTC/FDPT-AR) (AAAI 2027), updating only the AR generator while keeping the tokenizer frozen.

Both `batch_size` and `eval_batch_size` are global across eight GPUs. Joint training uses 256 images per step. The joint runs stop at 750,000 steps (about 150 epochs) while keeping the 2M-step learning rate schedule.

Each launch creates a separate run directory under `train-log/experiments/<RUN_NAME>/` for checkpoints and temporary evaluation images. Runs can reuse the validation reference images and FDPT initialization cache.

SwanLab logs locally by default. Set `SWANLAB_MODE=online` to upload the run configuration, metrics and previews, including training images. Resuming online also syncs earlier local logs and previews.

During joint training, reconstruction uses the EMA tokenizer. Generation uses the current tokenizer and AR weights with CFG 2.0 and no AUX guidance. For the paper results, use the released EMA checkpoints and the [evaluation settings above](#generation-gfid-and-is).

Before FDPT, set `JOINT_CKPT` to the matching joint training checkpoint directory.

### SP-AR-B-256

Train the tokenizer and Base AR jointly from scratch on 256×256 images.

```bash
AR_SIZE=base RUN_NAME=SP-AR-B-256 \
EXPERIMENT_CONFIG=configs/experiments/SPAR-B-256.yaml \
  bash runs/train.sh 0,1,2,3,4,5,6,7 \
    exp_total_phase_steps=750000 eval_batch_size=200
```

Freeze the tokenizer and fine-tune the AR for 5,000 FDPT steps.

```bash
RUN_NAME=SP-AR-B-256-FDPT \
EXPERIMENT_CONFIG=configs/experiments/SPAR-B-256.yaml \
  bash runs/train_fdpt.sh 0,1,2,3,4,5,6,7 \
    batch_size=256 eval_batch_size=200 \
    fdpt_max_steps=5000 \
    fdpt_init_ckpt_path="${JOINT_CKPT:?set JOINT_CKPT}/generator_ema.safetensors" \
    fdpt_tokenizer_ckpt_path="$JOINT_CKPT"
```

### SP-AR-L-256

Train the tokenizer and XLarge AR jointly from scratch on 256×256 images.

```bash
AR_SIZE=xlarge RUN_NAME=SP-AR-L-256 \
EXPERIMENT_CONFIG=configs/experiments/SPAR-L-256.yaml \
  bash runs/train.sh 0,1,2,3,4,5,6,7 \
    exp_total_phase_steps=750000 eval_batch_size=200
```

Freeze the tokenizer and fine-tune the AR for 10,000 FDPT steps.

```bash
AR_SIZE=xlarge RUN_NAME=SP-AR-L-256-FDPT \
EXPERIMENT_CONFIG=configs/experiments/SPAR-L-256.yaml,configs/train/ar_fdpt_25k.yaml \
  bash runs/train_fdpt.sh 0,1,2,3,4,5,6,7 \
    batch_size=128 eval_batch_size=200 \
    fdpt_max_steps=10000 \
    fdpt_init_ckpt_path="${JOINT_CKPT:?set JOINT_CKPT}/generator_ema.safetensors" \
    fdpt_tokenizer_ckpt_path="$JOINT_CKPT"
```

### SP-AR-B-512

Train the tokenizer and Base AR jointly from scratch on 512×512 images. The auxiliary head after the third AR block uses a cross-entropy weight of 0.25 relative to the main head.

```bash
AR_SIZE=base RUN_NAME=SP-AR-B-512 \
EXPERIMENT_CONFIG=configs/experiments/SPAR-B-512.yaml \
  bash runs/train.sh 0,1,2,3,4,5,6,7 \
    exp_total_phase_steps=750000 eval_batch_size=200
```

Freeze the tokenizer and fine-tune the AR for 10,000 FDPT steps.

```bash
RUN_NAME=SP-AR-B-512-FDPT \
EXPERIMENT_CONFIG=configs/experiments/SPAR-B-512.yaml,configs/train/ar_fdpt_25k.yaml \
  bash runs/train_fdpt.sh 0,1,2,3,4,5,6,7 \
    batch_size=128 eval_batch_size=200 \
    fdpt_max_steps=10000 \
    fdpt_init_ckpt_path="${JOINT_CKPT:?set JOINT_CKPT}/generator_ema.safetensors" \
    fdpt_tokenizer_ckpt_path="$JOINT_CKPT"
```

To evaluate your own checkpoints, use the joint tokenizer for [reconstruction](#reconstruction-rfid) and pair it with `generator_ema.safetensors` from joint training or FDPT for [generation](#generation-gfid-and-is). Set `RECON_DIR` and `OUTPUT_DIR` to fresh directories.

## 📚 6. Citation

```bibtex
@article{zhang2026learning,
  title={Learning Spatial-Pyramid Visual Representations for Autoregressive Image Generation},
  author={Zhang, Jinhua and Zhang, Leheng and Long, Wei and Zhang, Zihong and Ji, Xinchun and Jiang, Xun and Gu, Shuhang},
  journal={arXiv preprint arXiv:2612.30465},
  year={2026}
}
```

## 📄 7. License

The repository uses [Apache 2.0](LICENSE) unless a file specifies a different license. [`sp_ar/dataset.py`](sp_ar/dataset.py) is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [third-party code notices](THIRD_PARTY_NOTICES.md) and [resource licenses](resources/SOURCES.md).

## 📩 8. Contact

If you have any questions, feel free to reach out at [jinhua.zjh@gmail.com](mailto:jinhua.zjh@gmail.com).
