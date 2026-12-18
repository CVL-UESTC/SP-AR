#!/usr/bin/env python
"""Standalone Fréchet Distributional Post-Training for the spatial-pyramid AR generator."""

import copy
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision.utils
import yaml
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, ProjectConfiguration
from omegaconf import OmegaConf
from tqdm import tqdm

from sp_ar.experiment_tracking import (
    DurableTracker,
    flush_tracking,
    initialize_tracking,
    tracking_image,
)
from fdpt.replay import (
    replay_cfg_logits,
    straight_through_decode,
)
from fdpt.runtime import (
    build_cache_manifest,
    InceptionObjective,
    cache_complete,
    evaluate_gfid,
    generate_png_cache,
    load_fdpt_checkpoint,
    save_fdpt_checkpoint,
    score_png_cache,
    set_learning_rate,
    sha256_file,
    warm_start_queue,
)
from sp_ar.model_ar import validate_aux_sampling_weight
from sp_ar.utils import (
    autocast_context,
    ema_update,
    main_process_result,
    img_denormalize,
    per_process_batch_size,
    print0,
    seed_everything,
    unwrap_model,
)
from sp_ar.weights import load_ar_model, load_decoder, load_quantizer


def _load_components(config, device):
    if not config.get("fdpt_init_ckpt_path") or not config.get("fdpt_tokenizer_ckpt_path"):
        raise ValueError(
            "Set fdpt_init_ckpt_path to an AR .safetensors file and fdpt_tokenizer_ckpt_path to a tokenizer directory"
        )
    tokenizer_source = Path(config.fdpt_tokenizer_ckpt_path).expanduser()
    paths = {
        "quantizer": tokenizer_source / "encoder_ema.safetensors",
        "decoder": tokenizer_source / "decoder_ema.safetensors",
        "generator": Path(config.fdpt_init_ckpt_path).expanduser(),
    }
    quantizer = load_quantizer(config, paths["quantizer"], device)
    decoder = load_decoder(config, paths["decoder"], device)
    raw_ar = load_ar_model(config, paths["generator"], device).requires_grad_(True)
    return quantizer, decoder, raw_ar, paths


def _prepare_cache(accelerator, config, cache_ar, quantizer, decoder, manifest, cache_hash):
    cache_dir = Path(str(config.fdpt_init_cache_root)) / cache_hash
    image_dir = cache_dir / "images"

    def cache_ready():
        manifest_path = cache_dir / "manifest.json"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if manifest_path.is_file():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError(f"FDPT cache manifest mismatch: {manifest_path}")
        elif next(image_dir.glob("sample_*.png"), None) is not None:
            raise ValueError(f"FDPT cache has images but no trusted manifest: {image_dir}")
        else:
            # Publish the recipe before sampling so a partial cache can be repaired.
            pending_manifest = manifest_path.with_suffix(f".{os.getpid()}.tmp")
            pending_manifest.write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            pending_manifest.replace(manifest_path)
        # Older interrupted runs left temporary files visible to the FID scanner.
        for partial in image_dir.glob("sample_????????.rank[0-9]*.[0-9]*.tmp.png"):
            partial.unlink(missing_ok=True)
        return cache_complete(image_dir, int(config.fdpt_num_samples))

    if not main_process_result(accelerator, cache_ready):
        generate_png_cache(accelerator, config, cache_ar, quantizer, decoder, image_dir, clear=False)
    return cache_dir, image_dir


def _write_initial_metrics(cache_dir, save_dir, objective, gfid):
    initial_fd = objective.distance(*objective.queue.current_stats()).item()
    (cache_dir / "metrics.yaml").write_text(
        yaml.safe_dump({"gFID": gfid, "initial_fd": {"inception": initial_fd}, "cache_hash": cache_dir.name}),
        encoding="utf-8",
    )
    # Both ARs start from the same weights. The cached gFID is the step-zero evaluation.
    (save_dir / "initial_metrics.yaml").write_text(
        yaml.safe_dump({"init_gFID": gfid, "eval_gFID": gfid, "eval_reused_init_cache": True}),
        encoding="utf-8",
    )
    print0(f"[FDPT init] gFID={gfid:.4f}, FD={initial_fd:.4f}")


def _resume_recipe(config, manifest):
    # Log paths and tracking IDs can change without changing the training trajectory.
    schedule_fields = (
        "batch_size", "lr_ar", "lr_ar_min", "ar_beta1", "ar_beta2", "weight_decay_ar",
        "warmup_steps", "fdpt_lr_horizon_steps", "fdpt_max_steps", "grad_clip_ar",
        "ar_ema_halflife", "fdpt_ema_beta",
    )
    return {
        "init_cache": manifest,
        "rollout_ar": "current",
        "evaluation_ar": "ema",
        "straight_through": "full_codebook_softmax",
        "fd_normalization_epsilon": 0.01,
        "inception_sha256": sha256_file(Path(config.fdpt_inception_weights_path).expanduser()),
        "reference_sha256": sha256_file(config.eval_fid_ref_path),
        "training": {name: config[name] for name in schedule_fields},
    }


def main(config):
    torch.backends.cudnn.benchmark = True
    if config.fdpt_prepare_only and config.fdpt_resume_ckpt_path:
        raise ValueError("fdpt_prepare_only cannot be combined with fdpt_resume_ckpt_path")
    save_dir = Path(os.environ.get("EXPERIMENT_SAVE_DIR", str(config.save_dir)))
    save_dir.mkdir(parents=True, exist_ok=True)
    tracker = DurableTracker(config)
    accelerator = Accelerator(
        mixed_precision=str(config.precision) if str(config.precision) in {"bf16", "fp16"} else "no",
        log_with=tracker,
        project_config=ProjectConfiguration(project_dir=save_dir, logging_dir=save_dir),
        # Other ranks wait while rank zero scores the full set of generated images.
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=2))],
    )
    local_batch = per_process_batch_size(config.batch_size, accelerator.num_processes, "batch_size")
    per_process_batch_size(config.eval_batch_size, accelerator.num_processes, "eval_batch_size")
    if config.fdpt_num_samples <= 0 or config.fdpt_num_samples % config.eval_batch_size:
        raise ValueError("fdpt_num_samples must be a positive multiple of eval_batch_size")
    for name in ("eval_freq", "ckpt_freq", "log_freq", "visualize_freq"):
        if config[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if config.ckpt_freq % config.eval_freq:
        raise ValueError("ckpt_freq must be divisible by eval_freq")
    config.ar_aux_sampling_weight = validate_aux_sampling_weight(
        config.ar_aux_sampling_weight, config.ar_aux_layer
    )
    seed_everything(int(config.seed) + accelerator.process_index)
    if bool(config.get("use_tf32", True)):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if accelerator.is_main_process:
        (save_dir / "resolved_config.yaml").write_text(
            OmegaConf.to_yaml(config, resolve=True), encoding="utf-8"
        )
    quantizer, decoder, raw_ar, paths = _load_components(config, accelerator.device)
    manifest, cache_hash = main_process_result(
        accelerator, build_cache_manifest, config, paths, world_size=accelerator.num_processes
    )
    resume_path = config.fdpt_resume_ckpt_path
    objective = InceptionObjective(config, accelerator.device)
    if not resume_path:
        cache_dir, image_dir = _prepare_cache(
            accelerator, config, raw_ar, quantizer, decoder, manifest, cache_hash
        )
        warm_start_queue(accelerator, config, objective, image_dir)
        initial_gfid = score_png_cache(accelerator, config, image_dir)
        main_process_result(accelerator, _write_initial_metrics, cache_dir, save_dir, objective, initial_gfid)
        if config.fdpt_prepare_only:
            return
        # Cache generation deliberately owns its sampling RNG. Reset the
        # training stream so a newly generated and an already complete cache
        # lead to identical FDPT rollouts.
        seed_everything(int(config.seed) + accelerator.process_index)

    ema_ar = copy.deepcopy(raw_ar).requires_grad_(False)
    metadata = {"recipe": main_process_result(accelerator, _resume_recipe, config, manifest)}
    optimizer = torch.optim.AdamW(
        raw_ar.parameters(),
        lr=float(config.lr_ar),
        betas=(float(config.ar_beta1), float(config.ar_beta2)),
        weight_decay=float(config.weight_decay_ar),
    )
    raw_ar, optimizer = accelerator.prepare(raw_ar, optimizer)
    raw_ar.eval()
    start_step = 0
    saved_tracking = None
    if resume_path:
        start_step, saved_tracking = load_fdpt_checkpoint(
            accelerator, Path(resume_path), raw_ar, ema_ar, optimizer, objective.queue, metadata
        )
        if start_step > int(config.fdpt_max_steps):
            raise ValueError(
                f"FDPT resume step {start_step} exceeds fdpt_max_steps={config.fdpt_max_steps}"
            )
    metadata["tracking"] = initialize_tracking(
        accelerator,
        tracker,
        saved_tracking=saved_tracking,
        full_resume=bool(resume_path),
        start_step=start_step,
    )
    if not resume_path and accelerator.is_main_process:
        accelerator.log(
            {
                "fdpt/init_gFID": initial_gfid,
                "eval/gFID": initial_gfid,
            },
            step=0,
        )

    normalized_codebook = quantizer.normalized_codebook()
    ema_rate = 0.5 ** (1.0 / float(config.ar_ema_halflife))
    ckpt_dir = save_dir / "ckpts"
    max_steps = int(config.fdpt_max_steps)
    progress = tqdm(
        range(start_step, max_steps), disable=not accelerator.is_main_process,
        dynamic_ncols=True, desc="FDPT",
    )
    for step in progress:
        lr = set_learning_rate(optimizer, step, config)
        class_ids = torch.randint(
            0, int(config.num_classes) - 1, (local_batch,), device=accelerator.device
        )
        labels = torch.nn.functional.one_hot(class_ids, int(config.num_classes)).float()
        with autocast_context(accelerator.device, config.precision):
            sampled_tokens = unwrap_model(raw_ar).sampling(
                labels, cfg=config.cfg, ar_aux_sampling_weight=config.ar_aux_sampling_weight
            )

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(accelerator.device, config.precision):
            logits = replay_cfg_logits(raw_ar, sampled_tokens, labels, config)
            images = straight_through_decode(
                logits, sampled_tokens, normalized_codebook, decoder, labels, config
            )
            images_01 = img_denormalize(images)
            loss, inception_fd, features = objective.training_loss(
                images_01, accelerator.num_processes
            )
        accelerator.backward(loss)
        grad_norm = accelerator.clip_grad_norm_(raw_ar.parameters(), float(config.grad_clip_ar))
        finite = torch.isfinite(grad_norm).to(torch.int32)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if finite.item():
            optimizer.step()
            if not accelerator.optimizer_step_was_skipped:
                objective.queue.update(features)
                ema_update(unwrap_model(raw_ar), ema_ar, ema_rate)
            else:
                optimizer.zero_grad(set_to_none=True)
                print0(f"[FDPT] Step {step + 1}: optimizer step skipped")
        else:
            optimizer.zero_grad(set_to_none=True)
            print0(f"[FDPT] Step {step + 1}: non-finite gradient, update skipped")

        current = step + 1
        if accelerator.is_main_process and current % int(config.log_freq) == 0:
            metrics = {
                "fdpt/loss": float(loss.detach().item()),
                "fdpt/grad_norm": float(grad_norm),
                "lr/lr_ar": lr,
                "fdpt/fd_inception": float(inception_fd.detach().item()),
            }
            accelerator.log(metrics, step=current)
            progress.set_postfix({"fdpt/fd_inception": f"{metrics['fdpt/fd_inception']:.4f}"})

        if accelerator.is_main_process and current % int(config.visualize_freq) == 0:
            grid = torchvision.utils.make_grid(
                images_01[: int(config.visualize_img_num)].detach()
            )
            accelerator.log({"visualization/fdpt": tracking_image(grid)}, step=current)

        fid_suffix = ""
        if current % int(config.eval_freq) == 0:
            gfid = evaluate_gfid(accelerator, config, ema_ar, quantizer, decoder, current)
            fid_suffix = f"-gFID={gfid:.4f}"
            if accelerator.is_main_process:
                accelerator.log({"eval/gFID": gfid}, step=current)

        periodic_checkpoint = current % int(config.ckpt_freq) == 0
        if periodic_checkpoint or current == max_steps:
            prefix = "" if periodic_checkpoint else "last-"
            path = ckpt_dir / f"{prefix}FDPT-Step={current}{fid_suffix}"
            flush_tracking(accelerator)
            save_fdpt_checkpoint(
                accelerator, path, raw_ar, ema_ar, optimizer, objective.queue, current, metadata,
            )

    accelerator.end_training()


if __name__ == "__main__":
    from sp_ar.utils import load_config

    main(load_config())
