"""Runtime helpers shared by FDPT preparation, training, and evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from fdpt.losses import (
    compute_frechet_distance_loss,
    diff_all_gather,
    load_reference_stats,
    precompute_sigma_ref_sqrt,
)
from fdpt.queue import FeatureQueue
from fdpt.repr_models import DifferentiableInception
from sp_ar.fid import compute_fid
from sp_ar.utils import (
    autocast_context, img_norm_to_uint8, main_process_result, per_process_batch_size,
    unpatchify, unwrap_model,
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_safetensors_prefix(path: str | Path, prefix: str) -> str:
    """Hash one logical module inside a safetensors checkpoint."""
    digest = hashlib.sha256()
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = sorted(key for key in handle.keys() if key.startswith(prefix))
        if not keys:
            raise RuntimeError(f"No {prefix} tensors found in checkpoint: {path}")
        for key in keys:
            tensor = handle.get_tensor(key).detach().contiguous()
            digest.update(key.encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(json.dumps(list(tensor.shape)).encode())
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def build_cache_manifest(config, weight_paths, *, world_size):
    """Hash the three EMA weight sources and the settings that determine the sampled PNGs."""
    weights = {}
    for name, path in weight_paths.items():
        digest = sha256_safetensors_prefix(path, "quantizer.") if name == "quantizer" else sha256_file(path)
        weights[name] = {"path": str(path.resolve()), "sha256": digest}
    manifest = {
        "version": 3,
        "weights": weights,
        "image_size": config.image_size,
        "token_counts": list(config.Encoder.spatial_pyramid_token_counts),
        "grids": list(config.Encoder.spatial_pyramid_grids),
        "cfg": config.cfg,
        "ar_aux_layer": config.ar_aux_layer,
        "ar_aux_sampling_weight": config.ar_aux_sampling_weight,
        "num_classes": config.num_classes,
        "seed": config.seed,
        "precision": config.precision,
        "use_tf32": bool(config.get("use_tf32", True)),
        "num_samples": config.fdpt_num_samples,
        "world_size": world_size,
        "eval_batch_size": config.eval_batch_size,
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return manifest, hashlib.sha256(encoded).hexdigest()[:16]


def _image_path(folder: Path, index: int) -> Path:
    return folder / f"sample_{index:08d}.png"


def cache_complete(folder: Path, num_samples: int) -> bool:
    paths = (_image_path(folder, index) for index in range(num_samples))
    return folder.is_dir() and all(path.is_file() and path.stat().st_size > 0 for path in paths)


def hard_decode(quantizer, decoder, token_ids, labels, config):
    codes = quantizer.get_codes(token_ids)
    patches = decoder(codes, labels)
    return unpatchify(patches, int(config.image_size), int(config.patch_size))


@torch.no_grad()
def generate_png_cache(
    accelerator,
    config,
    ar_model,
    quantizer,
    decoder,
    output_dir: Path,
    *,
    clear: bool,
) -> None:
    num_samples = int(config.fdpt_num_samples)
    world = accelerator.num_processes
    local_batch = per_process_batch_size(config.eval_batch_size, world, "eval_batch_size")
    if accelerator.is_main_process:
        if clear:
            shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    torch.manual_seed(int(config.seed) + accelerator.process_index)
    local_indices = range(accelerator.process_index, num_samples, world)
    # Replay every batch during repair so missing PNGs get the same random draws.
    for begin in tqdm(
        range(0, len(local_indices), local_batch),
        disable=not accelerator.is_local_main_process,
        desc="FDPT sampling",
        dynamic_ncols=True,
    ):
        indices = local_indices[begin : begin + local_batch]
        index_tensor = torch.tensor(indices, device=accelerator.device, dtype=torch.long)
        class_ids = index_tensor.remainder(int(config.num_classes) - 1)
        labels = torch.nn.functional.one_hot(class_ids, int(config.num_classes)).float()
        with autocast_context(accelerator.device, config.get("precision", "bf16")):
            tokens = ar_model.sampling(
                labels, cfg=config.cfg, ar_aux_sampling_weight=config.ar_aux_sampling_weight,
            )
            images = hard_decode(quantizer, decoder, tokens, labels, config)
        images = img_norm_to_uint8(images.float()).permute(0, 2, 3, 1).cpu().numpy()
        for index, image in zip(indices, images):
            path = _image_path(output_dir, index)
            if not path.is_file() or path.stat().st_size == 0:
                pending = path.with_name(
                    f"{path.stem}.rank{accelerator.process_index}.{os.getpid()}.tmp"
                )
                Image.fromarray(image).save(pending, format="PNG")
                pending.replace(path)
    accelerator.wait_for_everyone()
    if not main_process_result(accelerator, cache_complete, output_dir, num_samples):
        raise RuntimeError(f"FDPT image cache is incomplete: {output_dir}")


class PngDataset(Dataset):
    def __init__(self, folder: Path, indices: range):
        self.folder = folder
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        with Image.open(_image_path(self.folder, self.indices[index])) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


class InceptionObjective:
    """FDPT's frozen Inception network, target statistics, and online feature queue."""

    def __init__(self, config, device):
        self.model = DifferentiableInception(config.fdpt_inception_weights_path).to(device)
        self.queue = FeatureQueue(self.model.feat_dim, config.fdpt_ema_beta).to(device)
        self.mu_ref, self.sigma_ref = load_reference_stats(config.eval_fid_ref_path, device)
        self.sigma_ref_sqrt = precompute_sigma_ref_sqrt(self.sigma_ref)

    def distance(self, mu, sigma):
        return compute_frechet_distance_loss(
            self.mu_ref, self.sigma_ref, mu=mu, sigma=sigma,
            sigma_ref_sqrt=self.sigma_ref_sqrt,
        )

    def training_loss(self, images, world_size):
        features = diff_all_gather(self.model(images)).double()
        fd = self.distance(*self.queue.build_stats(features))
        normalized_fd = fd / (fd.detach() + 0.01)
        return world_size * normalized_fd, fd, features


@torch.no_grad()
def warm_start_queue(accelerator, config, objective, image_dir: Path) -> None:
    indices = range(accelerator.process_index, config.fdpt_num_samples, accelerator.num_processes)
    local_batch = per_process_batch_size(config.eval_batch_size, accelerator.num_processes, "eval_batch_size")
    loader = DataLoader(
        PngDataset(image_dir, indices), batch_size=local_batch,
        num_workers=int(config.num_workers), pin_memory=True,
    )
    for images in tqdm(loader, disable=not accelerator.is_local_main_process, desc="FDPT features"):
        images = images.to(accelerator.device, non_blocking=True)
        features = diff_all_gather(objective.model(images))
        objective.queue.accumulate_initial(features)
    objective.queue.finalize_initial()
    accelerator.wait_for_everyone()


def set_learning_rate(optimizer, step: int, config) -> float:
    warmup = int(config.warmup_steps)
    if step < warmup:
        lr = float(config.lr_ar) * (step + 1) / warmup
    else:
        horizon = int(config.fdpt_lr_horizon_steps)
        progress = min((step - warmup) / max(1, horizon - warmup), 1.0)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        lr = float(config.lr_ar_min) + (float(config.lr_ar) - float(config.lr_ar_min)) * cosine
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def _cpu_state_dict(model):
    return {key: value.detach().cpu().contiguous() for key, value in unwrap_model(model).state_dict().items()}


def save_fdpt_checkpoint(
    accelerator, path: Path, raw_model, ema_model, optimizer, queue,
    step: int, metadata: dict,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        save_file(_cpu_state_dict(raw_model), str(path / "generator.safetensors"))
        save_file(_cpu_state_dict(ema_model), str(path / "generator_ema.safetensors"))
        torch.save(optimizer.state_dict(), path / "optimizer_generator.bin")
        torch.save({"step": step}, path / "scheduler_generator.pkl")
        torch.save(
            {"inception": queue.state_dict()},
            path / "fdpt_queues.pt",
        )
        torch.save(
            {
                "training_step_mode": "fdpt",
                "global_step": step,
                "world_size": accelerator.num_processes,
                **metadata,
            },
            path / "extra_state.pt",
        )
    torch.save(capture_rng_state(), path / f"random_states_{accelerator.process_index}.pkl")
    accelerator.wait_for_everyone()


def load_fdpt_checkpoint(
    accelerator, path: Path, raw_model, ema_model, optimizer, queue,
    expected_metadata: dict,
):
    extra = torch.load(path / "extra_state.pt", map_location="cpu", weights_only=False)
    if extra.get("training_step_mode") != "fdpt":
        raise ValueError(f"Not an FDPT checkpoint: {path}")
    if int(extra.get("world_size", -1)) != accelerator.num_processes:
        raise ValueError("FDPT resume requires the same world size")
    if extra.get("recipe") != expected_metadata["recipe"]:
        raise ValueError("FDPT resume requires the same source weights, sampling and training recipe")
    unwrap_model(raw_model).load_state_dict(load_file(str(path / "generator.safetensors")), strict=True)
    unwrap_model(ema_model).load_state_dict(load_file(str(path / "generator_ema.safetensors")), strict=True)
    optimizer.load_state_dict(torch.load(path / "optimizer_generator.bin", map_location="cpu", weights_only=False))
    scheduler_state = torch.load(
        path / "scheduler_generator.pkl", map_location="cpu", weights_only=False
    )
    if int(scheduler_state.get("step", -1)) != int(extra["global_step"]):
        raise ValueError("FDPT scheduler/global-step checkpoint mismatch")
    queues = torch.load(path / "fdpt_queues.pt", map_location="cpu", weights_only=False)
    queue.load_state_dict(queues["inception"], strict=True)
    rng = torch.load(
        path / f"random_states_{accelerator.process_index}.pkl",
        map_location="cpu", weights_only=False,
    )
    restore_rng_state(rng)
    accelerator.wait_for_everyone()
    return int(extra["global_step"]), extra.get("tracking")


def score_png_cache(accelerator, config, image_dir):
    gfid, _ = main_process_result(
        accelerator, compute_fid, str(image_dir), str(config.eval_fid_ref_path),
        inception_weights_path=config.fdpt_inception_weights_path,
    )
    return gfid


def evaluate_gfid(accelerator, config, ar_model, quantizer, decoder, step):
    output_dir = Path(config.tmp_dir) / f"fdpt_eval_step_{step}" / "sample_images"
    rng_state = capture_rng_state()
    try:
        generate_png_cache(accelerator, config, ar_model, quantizer, decoder, output_dir, clear=True)
        gfid = score_png_cache(accelerator, config, output_dir)
        if accelerator.is_main_process and not bool(config.get("fdpt_keep_eval_images", False)):
            shutil.rmtree(output_dir.parent, ignore_errors=True)
        accelerator.wait_for_everyone()
        return gfid
    finally:
        restore_rng_state(rng_state)
