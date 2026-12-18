#!/usr/bin/env python
"""Generate full-resolution PNGs from a tokenizer and AR checkpoint.

With a class index, save a single preview grid. Otherwise save individual
PNGs with labels cycling across the ImageNet classes for gFID.
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import Accelerator
from accelerate.utils import gather_object
from PIL import Image
from tqdm import tqdm

from sp_ar.utils import (
    autocast_context,
    img_norm_to_uint8,
    resolve_checkpoint_weight_path,
    seed_everything,
    unpatchify,
    load_model_config as load_config,
)
from sp_ar.weights import load_ar_model, load_decoder, load_quantizer


def select_tokenizer_weight(ckpt_dir, component, mode):
    """Auto prefers EMA when available; explicit raw/EMA is strict."""
    if mode == "auto":
        ema_path = resolve_checkpoint_weight_path(ckpt_dir, component + "_ema", required=False)
        if ema_path is not None:
            return ema_path
    name = component + ("_ema" if mode == "true" else "")
    return resolve_checkpoint_weight_path(ckpt_dir, name)


def sampling_label_indices(global_indices: torch.Tensor, config, class_id=None):
    if class_id is None:
        return global_indices.remainder(int(config.num_classes) - 1).long()
    return torch.full_like(global_indices, class_id, dtype=torch.long)


@torch.no_grad()
def sample_patches(config, quantizer, decoder, ar_model, labels):
    token_ids = ar_model.sampling(
        labels,
        cfg=config.cfg,
        ar_aux_sampling_weight=config.ar_aux_sampling_weight,
        topK=config.get("topK", 0),
        topP=config.get("topP", 0.0),
    )
    codes = quantizer.get_codes(token_ids)
    return decoder(codes, labels)


def generate_batches(args, config, accelerator, quantizer, decoder, ar_model):
    device = accelerator.device
    global_batch_size = args.batch_size * accelerator.num_processes

    for start in tqdm(
        range(0, args.num_samples, global_batch_size),
        desc="Sampling",
        dynamic_ncols=True,
        disable=not accelerator.is_local_main_process,
    ):
        stop = min(start + global_batch_size, args.num_samples)
        batch_indices = range(start + accelerator.process_index, stop, accelerator.num_processes)
        if not batch_indices:
            yield []  # This rank still participates in gathering the last preview batch.
            continue
        global_idx = torch.tensor(batch_indices, device=device, dtype=torch.long)
        label_idx = sampling_label_indices(global_idx, config, args.class_id)
        labels = torch.nn.functional.one_hot(label_idx, config.num_classes).float()
        with autocast_context(device, config.get("precision", "no")):
            patches = sample_patches(config, quantizer, decoder, ar_model, labels)
        images = unpatchify(patches.float(), config.image_size, config.patch_size)
        images = img_norm_to_uint8(images).cpu().permute(0, 2, 3, 1).numpy()
        yield list(zip(batch_indices, label_idx.tolist(), images))


def save_class_grid(batches, output_path, num_samples, image_size, accelerator):
    columns = math.ceil(math.sqrt(num_samples))
    if accelerator.is_main_process:
        rows = math.ceil(num_samples / columns)
        grid = Image.new("RGB", (columns * image_size, rows * image_size), "white")

    for batch in batches:
        tiles = gather_object(batch)
        if accelerator.is_main_process:
            for index, _, image in tiles:
                origin = ((index % columns) * image_size, (index // columns) * image_size)
                grid.paste(Image.fromarray(image), origin)

    if accelerator.is_main_process:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # The launcher uses the finished grid as its completion marker.
        with TemporaryDirectory(dir=output_path.parent) as tmp:
            preview = Path(tmp) / "grid.png"
            grid.save(preview)
            preview.replace(output_path)
        print(f"Saved {num_samples} samples to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a single-class grid or a balanced set of individual PNGs.",
        allow_abbrev=False,
    )
    parser.add_argument("--configs", required=True)
    parser.add_argument("--tokenizer-ckpt", type=Path, required=True, help="Tokenizer checkpoint directory.")
    parser.add_argument("--ar-ckpt", type=Path, required=True, help="AR weights (.safetensors file).")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--class-id", type=int, help="Save only grid.png for one class (0-999 for ImageNet-1k).")
    parser.add_argument("--num-samples", type=int, help="Total images. Defaults to 16 for one class or 50000 split equally across all classes.")
    parser.add_argument("--batch-size", type=int, default=16, help="Per-rank batch size (default: %(default)s).")
    for component in ("quantizer", "decoder"):
        parser.add_argument(f"--{component}-ema", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="Override YAML values.")
    args = parser.parse_intermixed_args()
    for override in args.overrides:
        if override.startswith("-") or "=" not in override or not override.split("=", 1)[0]:
            parser.error(f"expected a key=value configuration override, got {override!r}")

    if args.num_samples is None:
        args.num_samples = 50_000 if args.class_id is None else 16
    if args.num_samples <= 0 or args.batch_size <= 0:
        parser.error("--num-samples and --batch-size must be positive")

    return args


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = True
    config = load_config(args.configs, args.overrides)
    output_dir = Path(args.output_dir)
    samples_dir = output_dir / "samples"
    by_class = args.class_id is not None
    num_classes = int(config.num_classes)
    if by_class and not 0 <= args.class_id < num_classes - 1:
        raise ValueError(f"--class-id must be in [0, {num_classes - 2}], got {args.class_id}")
    if not by_class:
        class_count = num_classes - 1  # The final label is reserved for classifier-free guidance.
        if args.num_samples % class_count:
            raise ValueError(f"All-class --num-samples must be a multiple of {class_count}, got {args.num_samples}")
        if samples_dir.is_symlink() or (
            samples_dir.exists() and (not samples_dir.is_dir() or any(samples_dir.iterdir()))
        ):
            raise ValueError(f"Choose a new or empty samples directory (not a symlink): {samples_dir}")

    enc_path = select_tokenizer_weight(args.tokenizer_ckpt, "encoder", args.quantizer_ema)
    dec_path = select_tokenizer_weight(args.tokenizer_ckpt, "decoder", args.decoder_ema)
    accelerator = Accelerator()
    device = accelerator.device
    seed_everything(int(config.seed) + accelerator.process_index)
    quantizer = load_quantizer(config, enc_path, device)
    dec = load_decoder(config, dec_path, device)
    ar_model = load_ar_model(config, args.ar_ckpt, device)
    batches = generate_batches(args, config, accelerator, quantizer, dec, ar_model)
    if by_class:
        save_class_grid(batches, output_dir / "grid.png", args.num_samples, config.image_size, accelerator)
        return

    if accelerator.is_main_process:
        samples_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    for batch in batches:
        for index, label, image in batch:
            with (samples_dir / f"{index:08d}_c{label:03d}.png").open("xb") as output:
                Image.fromarray(image).save(output, format="PNG")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print(f"Saved {args.num_samples} images to {samples_dir}")


if __name__ == "__main__":
    main()
