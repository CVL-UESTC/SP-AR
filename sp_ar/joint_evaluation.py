"""Periodic reconstruction and generation metrics for joint training."""

import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
import yaml
from accelerate.utils import broadcast, broadcast_object_list
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from sp_ar.fid import compute_fid
from sp_ar.reconstruction_metrics import TrainingMetricAccumulator
from sp_ar.utils import img_norm_to_uint8, img_uint8_to_norm, patchify, print0, unpatchify, unwrap_model


class IndexedPaddedEvalDataset(Dataset):
    """Pad eval batches so Accelerate can shard them evenly across ranks."""

    def __init__(self, dataset: Dataset, batch_size: int, num_processes: int):
        self.dataset = dataset
        self.original_size = len(dataset)
        global_batch = max(1, int(batch_size)) * max(1, int(num_processes))
        self.padded_size = math.ceil(self.original_size / global_batch) * global_batch

    def __len__(self):
        return self.padded_size

    def __getitem__(self, index):
        sample_index = index % self.original_size
        image, label = self.dataset[sample_index]
        return image, label, sample_index, index >= self.original_size


@torch.no_grad()
@torch._dynamo.disable
def sampling(enc, dec, ar_model, *, labels, **sampling_kwargs):
    token_ids = unwrap_model(ar_model).sampling(labels, **sampling_kwargs)
    return dec(unwrap_model(enc).quantizer.get_codes(token_ids), labels)


@torch.no_grad()
@torch._dynamo.disable
def reconstruction(enc, dec, x, labels):
    quant = enc(x, labels, quant_only=True)
    return dec(quant, labels)


def _reset_image_dir(folder):
    if folder.is_dir():
        shutil.rmtree(folder)
    else:
        folder.unlink(missing_ok=True)
    folder.mkdir(parents=True)


def _save_eval_pngs(images, folder, indices, valid_mask):
    indices = indices[valid_mask].tolist()
    images = img_norm_to_uint8(images[valid_mask]).permute(0, 2, 3, 1).cpu().numpy()
    for index, image in zip(indices, images):
        Image.fromarray(image).save(folder / f"eval_{index:08d}.png")


def _safe_cache_token(value):
    token = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value))
    return token.strip("._-") or "cache"


def _shared_gt_cache_path(config, eval_dataset_size):
    root = str(config.get("shared_gt_cache_dir", "") or "").strip()
    if not root:
        raise ValueError("shared_gt_cache_dir must be set for eval GT caching")
    eval_data_dir = str(config.get("eval_data_dir", ""))
    signature = {
        "eval_data_dir": os.path.abspath(eval_data_dir),
        "image_size": int(config.image_size),
        "patch_size": int(config.patch_size),
        "num_channels": int(config.num_channels),
        "eval_dataset_size": int(eval_dataset_size),
    }
    payload = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    dataset = _safe_cache_token(Path(eval_data_dir).name or "eval")
    return Path(root) / f"{dataset}_img{signature['image_size']}_center_n{eval_dataset_size}_{digest}" / "gt_images"


def _write_yaml_atomic(path, payload):
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(payload, stream)
    os.replace(tmp_path, path)


def _try_acquire_file_lock(lock_path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("a+b")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    except BaseException:
        lock.close()
        raise
    return lock


def _png_count(folder):
    return sum(1 for _ in folder.glob("*.png"))


def _acquire_eval_gt_cache(gt_dir, size, ready_path, accelerator, resources):
    """Return the writer's private PNG directory to all ranks, or None on a cache hit."""
    lock_path = gt_dir.with_name(".gt_images.lock")

    def cache_ready():
        return ready_path.is_file() and _png_count(gt_dir) == size

    def prepare():
        if cache_ready():
            return "ready", None
        lock = _try_acquire_file_lock(lock_path)
        if lock is None:
            return "wait", None
        resources.enter_context(lock)
        if cache_ready():  # Another job published between the first check and the lock.
            resources.close()
            return "ready", None
        ready_path.unlink(missing_ok=True)
        build = resources.enter_context(TemporaryDirectory(prefix=".gt-build-", dir=gt_dir.parent))
        staged_gt = Path(build) / gt_dir.name
        staged_gt.mkdir()
        return "write", staged_gt

    logged_wait = False
    while True:
        decision = ["failed", None]
        try:
            if accelerator.is_main_process:
                decision[:] = prepare()
        finally:
            if accelerator.num_processes > 1:
                broadcast_object_list(decision)
        action, staged_gt = decision
        if action == "failed":
            raise RuntimeError("Rank zero failed to prepare the shared GT cache")
        if action != "wait":
            return staged_gt
        if not logged_wait:
            print0(f"[Eval] Waiting for shared GT cache lock: {lock_path}")
            logged_wait = True
        time.sleep(5)


@torch.no_grad()
def run_periodic_evaluation(
    config, accelerator, eval_loader, *, step, recon_models, sample_models, sampling_kwargs,
    perceptual_loss,
):
    """Write one PNG per real image. Float metrics retain the padded loader's batch means."""
    size = eval_loader.dataset.original_size
    sample_dir = Path(config.tmp_dir) / "sample_images"
    recon_dir = Path(config.tmp_dir) / "recon_images"
    result_path = Path(config.tmp_dir) / f"eval_fid_step={step}.yaml"
    gt_dir = _shared_gt_cache_path(config, size)
    ready_path = gt_dir.with_name(".gt_images.ready")
    device = accelerator.device
    metrics = TrainingMetricAccumulator(device)
    rng = torch.cuda.default_generators[torch.cuda.current_device()] if device.type == "cuda" else torch.default_generator
    rng_state = rng.get_state()
    cache_resources = ExitStack()
    try:
        staged_gt = _acquire_eval_gt_cache(gt_dir, size, ready_path, accelerator, cache_resources)
        if accelerator.is_main_process:
            result_path.unlink(missing_ok=True)
            _reset_image_dir(sample_dir)
            _reset_image_dir(recon_dir)
        accelerator.wait_for_everyone()

        seed = int(config.seed or 0) + accelerator.process_index
        rng.manual_seed(seed)
        print0(f"[Eval] Sampling seed {seed} on {device} (base {config.seed}, rank {accelerator.process_index})")
        for imgs, class_ids, indices, padding in tqdm(
            eval_loader, disable=not accelerator.is_main_process, dynamic_ncols=True,
            file=sys.stdout, desc="Evaluating",
        ):
            images = img_uint8_to_norm(imgs)
            labels = F.one_hot(class_ids.to(device), int(config.num_classes)).float()
            patches = patchify(images, config.patch_size)
            recon = reconstruction(*recon_models, patches, labels)
            recon = unpatchify(recon, config.image_size, config.patch_size)
            metrics.update(images, recon, perceptual_loss)
            valid = ~padding.bool()
            _save_eval_pngs(recon, recon_dir, indices, valid)

            samples = sampling(*sample_models, labels=labels, **sampling_kwargs)
            samples = unpatchify(samples, config.image_size, config.patch_size)
            _save_eval_pngs(samples, sample_dir, indices, valid)
            if staged_gt is not None:
                _save_eval_pngs(images, staged_gt, indices, valid)

        accelerator.wait_for_everyone()
        # Send the rank-zero result directly, including a failure flag if scoring raises.
        scores = (0, 0.0, 0.0)
        try:
            if accelerator.is_main_process:
                folders = [sample_dir, recon_dir]
                if staged_gt is not None:
                    folders.append(staged_gt)
                for folder in folders:
                    count = _png_count(folder)
                    if count != size:
                        raise RuntimeError(f"Incomplete evaluation folder {folder}: expected {size} PNGs, found {count}")
                if staged_gt is not None:
                    if os.path.lexists(gt_dir):
                        gt_dir.rename(staged_gt.parent / "previous")  # Removed with this build directory.
                    staged_gt.rename(gt_dir)
                    ready_path.touch()
                    cache_resources.close()
                gfid, _ = compute_fid(sample_folder=str(sample_dir), fid_statistics_file=config.eval_fid_ref_path)
                rfid, _ = compute_fid(sample_folder=str(recon_dir), ref_folder=str(gt_dir))
                _write_yaml_atomic(result_path, {"rFID": rfid, "gFID": gfid})
                scores = (1, rfid, gfid)
        finally:
            result = broadcast(torch.tensor(scores, dtype=torch.float64, device=device))
        ok, rfid, gfid = result.tolist()
        if not ok:
            raise RuntimeError("Rank zero failed to compute evaluation metrics")
    finally:
        rng.set_state(rng_state)
        cache_resources.close()

    if accelerator.is_main_process:
        shutil.rmtree(sample_dir)
        shutil.rmtree(recon_dir)
    state = metrics.state
    lpips, ssim, psnr = state[:3] / state[3]
    return rfid, gfid, lpips, ssim, psnr
