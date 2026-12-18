#!/usr/bin/env python
"""Reconstruct images with a tokenizer checkpoint.

Outputs:
  - reconstructed PNGs under --recon-dir/recon_images
  - metrics JSON with training-compatible float LPIPS/PSNR/SSIM
  - optional reusable ground-truth PNGs under --gt-dir
"""

import argparse
import errno
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import Accelerator
from PIL import Image
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sp_ar.dataset import ImageFolderDataset
from sp_ar.model_lpips import LPIPS
from sp_ar.encoder import Encoder
from sp_ar.reconstruction_metrics import (
    TrainingMetricAccumulator,
    reconstruction_batch_indices,
)
from sp_ar.utils import (
    autocast_context,
    main_process_result,
    load_model_config as load_config,
    img_norm_to_uint8,
    img_uint8_to_norm,
    patchify,
    resolve_checkpoint_weight_path,
    seed_everything,
    unpatchify,
    print0,
)
from sp_ar.weights import load_decoder


torch.backends.cudnn.benchmark = True


def load_encoder_decoder(config, args, device):
    checkpoint = Path(args.weights)
    use_ema = args.ema == "true" or (
        args.ema == "auto"
        and (checkpoint / "encoder_ema.safetensors").is_file()
        and (checkpoint / "decoder_ema.safetensors").is_file()
    )
    enc_path = resolve_checkpoint_weight_path(checkpoint, "encoder_ema" if use_ema else "encoder")
    dec_path = resolve_checkpoint_weight_path(checkpoint, "decoder_ema" if use_ema else "decoder")
    enc = Encoder(config).eval().requires_grad_(False)
    enc.load_state_dict(load_file(str(enc_path)))
    return enc.to(device), load_decoder(config, dec_path, device), use_ema


@torch.no_grad()
def reconstruct_batch(
    config,
    enc,
    dec,
    imgs,
    class_ids,
    device: torch.device,
    *,
    training_metrics,
    perceptual_loss,
):
    imgs = imgs.to(device=device, dtype=torch.uint8)
    imgs_norm = img_uint8_to_norm(imgs)
    x = patchify(imgs_norm, config.patch_size)
    labels = F.one_hot(class_ids.to(device), config.num_classes).float()
    with autocast_context(device, config.get("precision", "no")):
        quant = enc(x, labels, quant_only=True)
        recon_patches = dec(quant, labels)

    recon_norm = unpatchify(
        recon_patches.float(), config.image_size, config.patch_size
    )
    # Keep this outside model autocast and before PNG quantization. The shared
    # helper uses the exact float input domains used by the training evaluator.
    training_metrics.update(imgs_norm, recon_norm, perceptual_loss)
    return img_norm_to_uint8(recon_norm)


class IndexedDataset(Dataset):
    def __init__(self, dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        img, label = self.dataset[index]
        return index, img, label


def _fid_image_paths(root: Path):
    """Yield the relative image paths that torch-fidelity scores recursively."""
    for directory, _, filenames in os.walk(root):
        for filename in filenames:
            if Path(filename).suffix.lower() in {".png", ".jpg", ".jpeg"}:
                yield (Path(directory) / filename).relative_to(root)


def check_reconstruction_directory(root: Path, expected: set[Path]):
    for path in _fid_image_paths(root):
        if path not in expected:
            raise ValueError(
                f"Unexpected image in reconstruction output: {root / path}. "
                "Use a new --recon-dir or move the stale images before rerunning."
            )


def save_chw_uint8_batch(images: torch.Tensor, root: Path, relpaths: list[Path]):
    images_np = images.detach().cpu().permute(0, 2, 3, 1).numpy()
    for image, relpath in zip(images_np, relpaths):
        out_path = root / relpath
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(out_path)


@contextmanager
def ground_truth_cache(target, expected: set[Path], *, input_dir, resolution, accelerator):
    """Yield a private directory to write on a cache miss, then publish the complete export."""
    if target is None:
        yield None
        return

    record = {"input_dir": str(Path(input_dir).resolve()), "resolution": int(resolution), "crop": "center"}
    marker = ".spar-gt.json"

    def check_images(folder):
        images = set(_fid_image_paths(folder))
        if images != expected:
            raise ValueError(f"GT image set does not match the selected validation images: {folder}")
        for relpath in images:
            path = folder / relpath
            if path.is_symlink() or path.stat().st_size == 0:
                raise ValueError(f"Invalid image in GT cache: {path}")

    def check_existing():
        manifest = target / marker
        if target.is_symlink() or not manifest.is_file() or json.loads(manifest.read_text()) != record:
            raise ValueError(f"GT cache at {target} does not match this input split, size and crop")
        check_images(target)

    with ExitStack() as resources:
        def prepare():
            if os.path.lexists(target):
                if target.is_symlink() or not target.is_dir() or any(target.iterdir()):
                    check_existing()
                    return None
            target.parent.mkdir(parents=True, exist_ok=True)
            return Path(resources.enter_context(TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent)))

        stage = main_process_result(accelerator, prepare)
        if stage is None:
            yield None
            return

        failure = None
        try:
            yield stage
        except Exception as exc:
            if accelerator.num_processes == 1:
                raise
            failure = f"rank {accelerator.process_index}: {exc}"

        if accelerator.num_processes > 1:
            failures = [None] * accelerator.num_processes
            torch.distributed.all_gather_object(failures, failure)
            for error in failures:
                if error is not None:
                    raise RuntimeError(f"GT export failed on {error}")

        def publish():
            check_images(stage)
            (stage / marker).write_text(json.dumps(record) + "\n", encoding="utf-8")
            try:
                stage.rename(target)
            except OSError as exc:
                # A concurrent reconstruction may have published the same cache first.
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
                check_existing()

        main_process_result(accelerator, publish)


def parse_args():
    parser = argparse.ArgumentParser(description="Tokenizer reconstruction export.", allow_abbrev=False)
    parser.add_argument("--configs", required=True)
    parser.add_argument("--weights", required=True, help="Tokenizer checkpoint directory.")
    parser.add_argument("--input-dir", required=True, help="ImageNet split with one subdirectory per class")
    parser.add_argument("--recon-dir", required=True)
    parser.add_argument("--gt-dir", type=Path, help="Create or reuse the reference PNGs in this directory.")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, help="Limit reconstruction to a subset (default: full validation split).")
    parser.add_argument("--ema", choices=["auto", "true", "false"], default="auto")
    args, overrides = parser.parse_known_args()
    for override in overrides:
        if override.startswith("-") or "=" not in override or not override.split("=", 1)[0]:
            parser.error(f"unexpected argument {override!r}; expected a key=value config override")
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be positive")
    return args, overrides


def main():
    args, overrides = parse_args()
    config = load_config(args.configs, overrides)
    accelerator = Accelerator()

    seed_everything(int(config.seed))
    device = accelerator.device
    dataset = ImageFolderDataset(
        path=args.input_dir,
        resolution=int(config.image_size),
        num_classes=int(config.num_classes),
        max_size=args.max_images,
    )
    total = len(dataset)
    relpaths = [Path(dataset.relative_path(i)).with_suffix(".png") for i in range(total)]
    expected = set(relpaths)
    if len(expected) != total:
        raise ValueError("Multiple input images map to the same PNG path. Use unique filenames within each directory.")
    recon_dir = Path(args.recon_dir)
    recon_image_dir = recon_dir / "recon_images"
    gt_dir = args.gt_dir
    if gt_dir is not None:
        target = gt_dir.resolve()
        for other in (Path(args.input_dir).resolve(), recon_image_dir.resolve()):
            if target.is_relative_to(other) or other.is_relative_to(target):
                raise ValueError(f"GT cache must be separate from input and reconstruction images: {gt_dir}")
        shared_fid_dir = (Path(__file__).resolve().parent / "resources" / "fid").resolve()
        if args.max_images is not None and target.parent == shared_fid_dir and target.match("val_*_gt_images"):
            raise ValueError("Use a run-specific --gt-dir for --max-images")

    main_process_result(accelerator, check_reconstruction_directory, recon_image_dir, expected)

    local_indices = reconstruction_batch_indices(
        total, args.batch_size, accelerator.num_processes, accelerator.process_index
    )
    local_dataset = IndexedDataset(dataset, local_indices)
    if total % (args.batch_size * accelerator.num_processes):
        print0(
            "[Metrics] Partial global batch: export does not repeat padding images; "
            "float metrics average actual batch values. Training's padded evaluation "
            "may differ for this dataset size."
        )
    loader = DataLoader(
        local_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=False,
    )

    enc, dec, use_ema = load_encoder_decoder(config, args, device)
    perceptual_loss = LPIPS().to(device).eval().requires_grad_(False)

    metrics_name = "metrics_ema.json" if use_ema else "metrics.json"
    metrics_path = recon_dir / metrics_name
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    training_metrics = TrainingMetricAccumulator(device)
    with ground_truth_cache(
        gt_dir, expected, input_dir=args.input_dir, resolution=config.image_size, accelerator=accelerator
    ) as gt_write_dir:
        for indices, imgs, class_ids in tqdm(
            loader,
            dynamic_ncols=True,
            desc="Reconstructing",
            disable=not accelerator.is_local_main_process,
        ):
            recon_u8 = reconstruct_batch(
                config,
                enc,
                dec,
                imgs,
                class_ids,
                device,
                training_metrics=training_metrics,
                perceptual_loss=perceptual_loss,
            )
            batch_relpaths = [relpaths[i] for i in indices.tolist()]
            save_chw_uint8_batch(recon_u8, recon_image_dir, batch_relpaths)
            if gt_write_dir is not None:
                save_chw_uint8_batch(imgs, gt_write_dir, batch_relpaths)

    training_metrics_state = accelerator.reduce(training_metrics.state, reduction="sum")
    if not accelerator.is_main_process:
        return

    metrics_out = {"num_images": total, **TrainingMetricAccumulator.from_tensor(training_metrics_state)}
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    print(f"Saved recon images: {recon_image_dir}")
    if gt_dir is not None:
        print(f"GT reference images: {gt_dir}")
    print(f"Saved metrics: {metrics_path}")
    print(json.dumps(metrics_out, indent=2))


if __name__ == "__main__":
    main()
