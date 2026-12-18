import copy
import gc
import math
import os
import random
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import InitProcessGroupKwargs, ProjectConfiguration
from torch.utils.data import DataLoader
from tqdm import tqdm

from sp_ar import utils
from sp_ar.dataset import ImageFolderDataset
from sp_ar.decoder import Decoder
from sp_ar.encoder import Encoder
from sp_ar.experiment_tracking import DurableTracker, initialize_tracking, tracking_image
from sp_ar.joint_evaluation import IndexedPaddedEvalDataset, reconstruction, run_periodic_evaluation, sampling
from sp_ar.model_ar import ARModel
from sp_ar.model_gan import GANLoss, FrozenDINOv2LargePatch14
from sp_ar.model_lpips import LPIPS


torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False


def _ar_ce_and_accuracy(logits, targets, stage_lengths, *, log_metrics=True):
    """Return token-mean CE/accuracy and optional detached stage CE means."""
    token_ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).view_as(targets)
    mean_ce = token_ce.mean()
    if not log_metrics:
        return mean_ce, None, {}

    accuracy = (logits.argmax(dim=-1) == targets).float().mean()
    stage_ce = {}
    for stage_idx, values in enumerate(token_ce.detach().split(stage_lengths, dim=1)):
        stage_name = "global" if stage_idx == 0 else f"local{stage_idx}"
        stage_ce[stage_name] = values.mean()
    return mean_ce, accuracy, stage_ce


def _ar_training_loss(
    ar_out, targets, stage_lengths, *, prior_weight, aux_weight, log_metrics
):
    """Compute the weighted AR objective and the metrics for the current log step."""
    final_ce, final_accuracy, final_stage_ce = _ar_ce_and_accuracy(
        ar_out.logits, targets, stage_lengths, log_metrics=log_metrics
    )
    combined_ce = final_ce
    if ar_out.aux_logits is not None:
        aux_ce, aux_accuracy, aux_stage_ce = _ar_ce_and_accuracy(
            ar_out.aux_logits, targets, stage_lengths, log_metrics=log_metrics
        )
        combined_ce = final_ce + aux_weight * aux_ce
    loss = prior_weight * combined_ce

    if not log_metrics:
        return loss, {}

    metrics = {
        "prior_loss/ar_loss": loss,
        "prior_loss/ar_ce_loss": final_ce,
        **{f"prior_loss/ar_ce_{stage}": ce for stage, ce in final_stage_ce.items()},
        "prior_loss/ar_weight": prior_weight,
        "prior_loss/correct_token_rate": final_accuracy,
        "prior_loss/supervised_token_count": float(targets.shape[1]),
    }
    if ar_out.aux_logits is not None:
        metrics.update({
            "prior_loss/ar_aux_ce_loss": aux_ce,
            **{f"prior_loss/ar_aux_ce_{stage}": ce for stage, ce in aux_stage_ce.items()},
            "prior_loss/ar_combined_ce_loss": combined_ce,
            "prior_loss/ar_aux_weight": aux_weight,
            "prior_loss/aux_correct_token_rate": aux_accuracy,
        })
    return loss, metrics


def _decoder_dino_alignment_loss(decoder_tokens, dino_target):
    """Align projected Decoder patches with a frozen DINO feature map."""
    batch, patch_count, channels = decoder_tokens.shape
    grid = math.isqrt(patch_count)
    if grid * grid != patch_count or channels != dino_target.shape[1]:
        raise ValueError("Decoder DINO alignment requires square patches and matching channels")
    features = decoder_tokens.transpose(1, 2).reshape(batch, channels, grid, grid)
    if features.shape[-2:] != dino_target.shape[-2:]:
        features = F.interpolate(
            features, size=dino_target.shape[-2:], mode="bilinear", align_corners=False
        )
    features = F.normalize(features.float(), dim=1)
    target = F.normalize(dino_target.float(), dim=1)
    return 1.0 - (features * target).sum(dim=1).mean()


def step_optimizer(model, optimizer, scheduler, ema_model=None, ema_rate=0.0):
    if _optimizer_lr(optimizer) > 0:
        utils.zero_nan_gradients(model)
        optimizer.step()
        utils.ema_update(model, ema_model, ema_rate)
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()


def _ar_weight_decay_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or any(key in name.lower() for key in ("bias", "norm", "adaln")):
            no_decay.append(param)
        else:
            decay.append(param)
    utils.print0(
        f"AR weight decay groups: {len(decay)} decay "
        f"({sum(p.numel() for p in decay):,} params), "
        f"{len(no_decay)} no-decay ({sum(p.numel() for p in no_decay):,} params)"
    )
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _optimizer_lr(optimizer):
    return max(group["lr"] for group in optimizer.param_groups)


@contextmanager
def evaluation_models(raw_models, ema_tokenizer):
    """Reconstruct with EMA weights and sample with the current training weights."""
    modes = {model: model.training for model in raw_models}
    try:
        for model in modes:
            model.eval()
        with torch.no_grad():
            yield ema_tokenizer, raw_models
    finally:
        for model, training in modes.items():
            model.train(training)


def _load_joint_resume_state(checkpoint, aux_architecture, total_steps, num_processes):
    path = Path(checkpoint)
    metadata = path / "extra_state.pt"
    if not metadata.is_file():
        raise ValueError(f"Expected a complete joint training checkpoint with extra_state.pt under {path}")
    state = torch.load(metadata, map_location="cpu", weights_only=False)
    if state["training_step_mode"] != "joint_single_step":
        raise ValueError("Full resume requires a joint training checkpoint")
    saved_aux = state["ar_aux_architecture"]
    if (
        saved_aux["head_enabled"] is not aux_architecture["head_enabled"]
        or saved_aux["layer"] != aux_architecture["layer"]
    ):
        raise ValueError("Full resume requires the same AR auxiliary-head architecture")
    step = state["global_step"]
    if type(step) is not int or not 0 <= step <= total_steps:
        raise ValueError(f"Invalid checkpoint step {step!r} for total_steps={total_steps}")
    if state["total_steps"] != total_steps:
        raise ValueError("Full resume requires the original total_steps learning-rate horizon")
    if state["total_yielded"] != step or not all(
        torch.is_tensor(state[key]) for key in ("dl_generator", "dl_generator_current")
    ):
        raise ValueError("Incomplete joint checkpoint: inconsistent training data position")

    expected_rng = {path / f"random_states_{rank}.pkl" for rank in range(num_processes)}
    if set(path.glob("random_states_*.pkl")) != expected_rng or not all(p.is_file() for p in expected_rng):
        raise ValueError("Full resume requires the random state file for each original training process")
    return state


def train(config):
    total_steps = int(config.total_steps)
    stop_step = int(config.get("exp_total_phase_steps") or total_steps)
    if not 0 < stop_step <= total_steps:
        raise ValueError("exp_total_phase_steps must be between 0 and total_steps")
    resume_path = config.get("resume_ckpt_path") or None
    dino_align_layer = int(config.decoder_dino_align_layer)
    if not 0 <= dino_align_layer < config.Decoder.layer_num:
        raise ValueError("decoder_dino_align_layer must index a decoder layer")

    if config.get("use_tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    save_dir = os.environ["EXPERIMENT_SAVE_DIR"]

    handlers = []
    if config.get("eval_data_dir"):
        # Rank zero scores the full validation set while the other ranks await its broadcast.
        handlers.append(InitProcessGroupKwargs(timeout=timedelta(hours=2)))
    tracker = DurableTracker(config)
    accelerator = Accelerator(
        mixed_precision=(
            config.precision if config.precision in ["fp16", "bf16"] else "no"
        ),
        log_with=tracker,
        project_config=ProjectConfiguration(project_dir=save_dir, logging_dir=save_dir),
        dataloader_config=DataLoaderConfiguration(even_batches=False),
        kwargs_handlers=handlers,
    )

    # prepare seed
    seed = int(config.seed) if config.seed is not None else 0
    utils.seed_everything(seed)

    dl_generator = torch.Generator()
    dl_generator.manual_seed(seed)
    worker_init = utils.make_worker_init_fn(seed)

    utils.print0(config)
    utils.print0(f"Global seed set to {config.seed}")

    # Models
    enc = Encoder(config)
    dec = Decoder(config)
    ar_model = ARModel(config)
    stage_lengths = ar_model.stage_lengths
    ar_aux_architecture = {"head_enabled": ar_model.ar_aux_layer is not None, "layer": ar_model.ar_aux_layer}
    if resume_path:
        training_state = _load_joint_resume_state(
            resume_path, ar_aux_architecture, total_steps, accelerator.num_processes
        )
        if training_state["global_step"] > stop_step:
            raise ValueError(f"Checkpoint step {training_state['global_step']} exceeds the requested stop step {stop_step}")
    else:
        training_state = {
            "training_step_mode": "joint_single_step",
            "ar_aux_architecture": ar_aux_architecture,
            "global_step": 0,
            "total_yielded": 0,
            "total_steps": total_steps,
            "tracking": None,
        }
    label_drop_prob = float(config.label_drop_prob)

    gan_loss = GANLoss(**config.GANLoss)
    dino_align_model = FrozenDINOv2LargePatch14(
        model_name=config.decoder_dino_align_model_name,
        pretrained_root=config.decoder_dino_align_pretrained_root,
        img_size=config.decoder_dino_align_img_size,
        patch_size=config.decoder_dino_align_patch_size,
    ).to(accelerator.device)
    perceptual_loss = LPIPS().to(accelerator.device).eval()

    ae_ema_rate = 0.5 ** (1 / config.ae_ema_halflife)
    ar_ema_rate = 0.5 ** (1 / config.ar_ema_halflife)
    enc_ema = copy.deepcopy(enc).requires_grad_(False).eval()
    dec_ema = copy.deepcopy(dec).requires_grad_(False).eval()
    ar_model_ema = copy.deepcopy(ar_model).requires_grad_(False).eval()
    utils.register_named_checkpoint_hooks(accelerator, [
        "encoder", "decoder", "encoder_ema", "decoder_ema", "discriminator", "generator", "generator_ema",
    ])

    opt_enc = torch.optim.AdamW(
        enc.parameters(),
        lr=config.lr_enc,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay_enc,
    )
    opt_ar = torch.optim.AdamW(
        _ar_weight_decay_groups(ar_model, config.weight_decay_ar),
        lr=config.lr_ar,
        betas=(config.ar_beta1, config.ar_beta2),
    )
    opt_dec = torch.optim.AdamW(
        dec.parameters(),
        lr=config.lr_dec,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay_dec,
    )
    opt_gan_loss = torch.optim.AdamW(
        gan_loss.parameters(),
        lr=config.lr_gan_loss,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay_gan,
    )

    num_classes = int(config.num_classes)
    dataset = ImageFolderDataset(
        path=config["data_dir"],
        resolution=config.image_size,
        num_classes=num_classes,
        training=True,
    )

    train_classes = dataset.classes
    train_batch_size_per_process = utils.per_process_batch_size(
        config.batch_size,
        accelerator.num_processes,
        "batch_size",
    )
    train_global_batch_size = train_batch_size_per_process * accelerator.num_processes
    utils.print0(
        f"Train dataset size: {len(dataset)}, "
        f"path: {config.data_dir}, "
        f"batch size: {train_batch_size_per_process} per GPU "
        f"x {accelerator.num_processes} GPUs = {train_global_batch_size} total"
    )

    train_loader = DataLoader(
        dataset,
        batch_size=train_batch_size_per_process,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
        worker_init_fn=worker_init,
        generator=dl_generator,
    )
    eval_loader = None
    if config.eval_data_dir is not None:
        eval_dataset = ImageFolderDataset(
            path=config["eval_data_dir"],
            resolution=config.image_size,
            num_classes=num_classes,
        )
        if eval_dataset.classes != train_classes:
            raise ValueError("Training and validation splits must contain the same class directories")
        eval_batch_size_per_process = utils.per_process_batch_size(
            config.eval_batch_size,
            accelerator.num_processes,
            "eval_batch_size",
        )
        eval_global_batch_size = eval_batch_size_per_process * accelerator.num_processes
        eval_dataset = IndexedPaddedEvalDataset(
            eval_dataset,
            batch_size=eval_batch_size_per_process,
            num_processes=accelerator.num_processes,
        )
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=eval_batch_size_per_process,
            shuffle=False,
            pin_memory=True,
            drop_last=False,
            generator=torch.Generator().manual_seed(seed),
        )
        utils.print0(
            f"Eval dataset size: {eval_dataset.original_size}, "
            f"padded eval size: {len(eval_dataset)}, "
            f"Eval dataset path: {config.eval_data_dir}, "
            f"batch size: {eval_batch_size_per_process} per GPU "
            f"x {accelerator.num_processes} GPUs = {eval_global_batch_size} total"
        )

    if accelerator.is_main_process and not resume_path:
        utils.print0("Calculating model stats...")
        utils.print_model_stats(config, accelerator.device, enc, dec, ar_model)

    (
        enc, dec, enc_ema, dec_ema, gan_loss, ar_model, ar_model_ema,
        opt_enc, opt_dec, opt_ar, opt_gan_loss, train_loader,
    ) = accelerator.prepare(
        enc, dec, enc_ema, dec_ema, gan_loss, ar_model, ar_model_ema,
        opt_enc, opt_dec, opt_ar, opt_gan_loss, train_loader,
    )
    if eval_loader is not None:
        eval_loader = accelerator.prepare(eval_loader)

    start_step = training_state["global_step"]

    # Named optimizer and scheduler order is part of the checkpoint format.
    optimizer_schedules = (
        ("encoder", opt_enc, "lr_enc"),
        ("decoder", opt_dec, "lr_dec"),
        ("generator", opt_ar, "lr_ar"),
        ("discriminator", opt_gan_loss, "lr_gan_loss"),
    )
    schedulers = {}
    for name, optimizer, lr_key in optimizer_schedules:
        schedulers[name] = utils.get_linear_schedule_with_warmup_peak(
            optimizer,
            num_warmup_steps=config.warmup_steps,
            num_peak_steps=config.peak_steps,
            num_training_steps=total_steps,
            base_lr=config[lr_key],
            end_lr=config[f"{lr_key}_min"],
        )
    for scheduler in schedulers.values():
        accelerator.register_for_checkpointing(scheduler)
    component_names = list(schedulers)

    data_layout = {
        "batch_size": config.batch_size,
        "num_processes": accelerator.num_processes,
        "num_workers": config.num_workers,
        "seed": seed,
        "batches_per_epoch": len(train_loader),
    }
    if resume_path:
        if training_state["data_layout"] != data_layout:
            raise ValueError("Full resume requires the original data layout, seed and worker count")
        utils.print0(f"Resuming joint training at step {start_step} from {resume_path}")
    else:
        training_state["data_layout"] = data_layout

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        root_dir = Path(save_dir)
        root_dir.mkdir(exist_ok=True, parents=True)
        ckpt_dir = Path(save_dir + "/ckpts")
        ckpt_dir.mkdir(exist_ok=True, parents=True)
        tmp_dir = Path(config.tmp_dir)
        tmp_dir.mkdir(exist_ok=True, parents=True)
    accelerator.wait_for_everyone()

    # Compilation
    if config.torch_compile:
        torch._dynamo.config.recompile_limit = 64
        if accelerator.num_processes > 1:
            # PyTorch 2.9 DDP graph splitting mishandles scalar intermediates
            # in the fixed-mask Decoder graph. Inductor compilation stays enabled.
            torch._dynamo.config.optimize_ddp = False
            utils.print0("torch.compile: disabled DDP graph splitting")
        enc = torch.compile(enc)
        enc_ema = torch.compile(enc_ema)
        dec = torch.compile(dec)
        dec_ema = torch.compile(dec_ema)
        ar_model = torch.compile(ar_model)

    train_loader = utils.InfiniteIterator(
        train_loader, dl_generator, seed=seed, process_index=accelerator.process_index,
        resume_state=training_state,
    )

    training_state["tracking"] = initialize_tracking(
        accelerator,
        tracker,
        saved_tracking=training_state["tracking"],
        full_resume=bool(resume_path),
        start_step=start_step,
    )

    if resume_path:
        # Restore rank-local RNG after rebuilding the prefetched data iterator and tracker.
        staged_files = utils.stage_named_checkpoint_state_files_for_load(
            accelerator, resume_path, component_names
        )
        try:
            accelerator.load_state(resume_path)
        finally:
            utils.cleanup_staged_checkpoint_state_files(accelerator, staged_files)
        # Accelerate treats RNG-load failures as nonfatal. Require the saved training stream.
        rng = torch.load(
            Path(resume_path) / f"random_states_{accelerator.process_index}.pkl",
            map_location="cpu", weights_only=False,
        )
        random.setstate(rng["random_state"])
        np.random.set_state(rng["numpy_random_seed"])
        torch.set_rng_state(rng["torch_manual_seed"])
        if accelerator.device.type == "cuda":
            torch.cuda.set_rng_state_all(rng["torch_cuda_manual_seed"])
        if start_step == stop_step:
            utils.print0(f"Joint training already completed at step {start_step}")
            accelerator.end_training()
            return

    uncond_labels = F.one_hot(
        torch.tensor([num_classes - 1], device=accelerator.device), num_classes,
    ).float()

    # Freeze D for the generator update. Its own detached update enables it temporarily.
    gan_loss.requires_grad_(False)
    # Joint-training previews use current AR logits with CFG 2, including the 512px run.
    sampling_kwargs = {"cfg": 2.0}
    opts = (
        (enc, opt_enc, schedulers["encoder"], enc_ema, ae_ema_rate),
        (dec, opt_dec, schedulers["decoder"], dec_ema, ae_ema_rate),
        (ar_model, opt_ar, schedulers["generator"], ar_model_ema, ar_ema_rate),
    )
    prior_weight = config.prior_ar_weight
    aux_weight = config.ar_aux_loss_weight
    dino_weight = config.decoder_dino_align_weight
    dino_warmup = config.decoder_dino_align_warmup_steps
    start_time = time.monotonic()
    for step in range(start_step, stop_step):
        current = step + 1
        log_metrics = current % config.log_freq == 0
        visualize = current % config.visualize_freq == 0
        evaluate = eval_loader is not None and current % config.eval_freq == 0

        imgs, class_ids = next(train_loader)
        imgs_main = utils.img_uint8_to_norm(imgs)
        x = utils.patchify(imgs_main, config.patch_size)
        ae_labels = F.one_hot(class_ids.to(accelerator.device), num_classes).float()
        ar_labels = ae_labels
        if label_drop_prob > 0:
            drop_mask = torch.rand((len(class_ids), 1), device=accelerator.device) < label_drop_prob
            ar_labels = torch.where(drop_mask, uncond_labels, ae_labels)

        enc_out = enc(x, ae_labels, log_metrics=log_metrics)
        x_hat, dec_dino_align_tokens = dec(enc_out.quant, ae_labels, dino_align_layer=dino_align_layer)
        imgs_hat = utils.unpatchify(x_hat, config.image_size, config.patch_size)

        # CE labels are discrete. The straight-through assignments carry AR gradients into the encoder.
        ar_targets = enc_out.indices.detach()
        ar_weight = utils.unwrap_model(ar_model).token_emb.weight
        ar_token_emb = enc_out.one_hot.to(dtype=ar_weight.dtype) @ ar_weight
        ar_out = ar_model(token_emb=ar_token_emb, labels=ar_labels)

        l2_loss = config.l2_weight * F.mse_loss(x, x_hat)
        lpips_loss = config.lpips_weight * perceptual_loss(imgs_main, imgs_hat).mean()
        ae_loss = l2_loss + lpips_loss
        dino_target = dino_align_model(imgs_main)
        decoder_dino_align_unweighted_loss = _decoder_dino_alignment_loss(dec_dino_align_tokens, dino_target)
        decoder_dino_align_weight = dino_weight
        if dino_warmup > 0:
            decoder_dino_align_weight *= min(1.0, step / dino_warmup)
        decoder_dino_align_loss = decoder_dino_align_weight * decoder_dino_align_unweighted_loss

        vq = enc_out.vq_loss
        quant_loss = config.commitment_loss_weight * vq.quant_loss

        gan_G_loss, gan_G_loss_dict = gan_loss(
            imgs_main, imgs_hat, global_step=step, loss="G", log_metrics=log_metrics,
        )
        gan_G_loss = gan_G_loss * config.gan_G_weight

        prior_ar_loss, ar_metrics = _ar_training_loss(
            ar_out, ar_targets, stage_lengths,
            prior_weight=prior_weight, aux_weight=aux_weight,
            log_metrics=log_metrics,
        )

        generator_loss = (
            ae_loss
            + prior_ar_loss
            + decoder_dino_align_loss
            + gan_G_loss
            + quant_loss
        )
        # backward and optimization
        accelerator.backward(generator_loss)
        for opt_args in opts:
            step_optimizer(*opt_args)

        gan_loss.requires_grad_(True)
        gan_D_loss, gan_D_loss_dict = gan_loss(
            imgs_main,
            imgs_hat,
            global_step=step,
            loss="D",
            log_metrics=log_metrics,
        )
        gan_D_loss = gan_D_loss * config.gan_D_weight
        accelerator.backward(gan_D_loss)
        step_optimizer(gan_loss, opt_gan_loss, schedulers["discriminator"])
        gan_loss.requires_grad_(False)

        metrics = {}
        fid_suffix = ""
        if visualize or evaluate:
            with evaluation_models(
                (enc, dec, ar_model), (enc_ema, dec_ema)
            ) as (recon_models, sample_models):
                if visualize:
                    viz_num = min(config.visualize_img_num, len(x))
                    viz_labels = ae_labels[:viz_num]
                    recon_patches = reconstruction(*recon_models, x[:viz_num], viz_labels)
                    sample_patches = sampling(*sample_models, labels=viz_labels, **sampling_kwargs)
                    if accelerator.is_main_process:
                        grid = torch.cat([x[:viz_num], recon_patches, sample_patches])
                        grid = utils.img_denormalize(utils.unpatchify(grid, config.image_size, config.patch_size))
                        grid = torchvision.utils.make_grid(grid, nrow=viz_num)
                        accelerator.log(
                            {"global_step": current, "visualization/imgs": tracking_image(grid)},
                            step=current,
                        )
                if evaluate:
                    rFID, gFID, eval_lpips, eval_ssim, eval_psnr = run_periodic_evaluation(
                        config, accelerator, eval_loader, step=current,
                        recon_models=recon_models, sample_models=sample_models,
                        sampling_kwargs=sampling_kwargs, perceptual_loss=perceptual_loss,
                    )

        if evaluate:
            fid_suffix = f"-rFID={rFID:.4f}-gFID={gFID:.4f}"
            metrics = {
                "eval/rFID": rFID,
                "eval/gFID": gFID,
                "eval/lpips": eval_lpips,
                "eval/psnr": eval_psnr,
                "eval/ssim": eval_ssim,
            }

            gc.collect()
            torch.cuda.empty_cache()

            accelerator.wait_for_everyone()

        # metrics
        if log_metrics:
            metrics.update({
                "ae_loss/l2_loss": l2_loss,
                "ae_loss/lpips_loss": lpips_loss,
                "ae_loss/loss": ae_loss,
                "ae_loss/vqloss": quant_loss.detach() + config.entropy_loss_weight * vq.entropy_loss,
                "vq/quant_loss": vq.quant_loss.detach(),
                "vq/entropy_loss": vq.entropy_loss,
                "vq/sample_entropy": vq.sample_entropy,
                "vq/batch_entropy": vq.batch_entropy,
                "vq/z_norm": vq.l2norm_z,
                "vq/code_norm": vq.l2norm_code,
                "GAN/gan_G_loss": gan_G_loss,
                "GAN/gan_D_loss": gan_D_loss,
                **ar_metrics,
                "decoder_dino_align/unweighted_loss": decoder_dino_align_unweighted_loss.detach(),
                "decoder_dino_align/loss": decoder_dino_align_loss,
                "decoder_dino_align/weight": decoder_dino_align_weight,
                "lr/lr_enc": _optimizer_lr(opt_enc),
                "lr/lr_dec": _optimizer_lr(opt_dec),
                "lr/lr_ar": _optimizer_lr(opt_ar),
                "lr/lr_gan_loss": _optimizer_lr(opt_gan_loss),
                **gan_G_loss_dict,
                **gan_D_loss_dict,
                "GAN/gan_G_loss_weight": config.gan_G_weight,
            })
        if metrics:
            metrics = {
                k: (
                    accelerator.reduce(v, reduction="mean").item()
                    if isinstance(v, torch.Tensor)
                    else v
                )
                for k, v in metrics.items()
            }
            accelerator.log(metrics, step=current)

        periodic = config.save_ckpt and current % config.ckpt_freq == 0
        if periodic or (config.save_ckpt and current == stop_step):
            prefix = "Phase=0" if periodic else "last"
            utils.save_training_state(
                accelerator,
                f"{save_dir}/ckpts/{prefix}-Step={current}{fid_suffix}",
                training_state,
                component_names,
                global_step=current,
                **train_loader.checkpoint_state(),
            )

        if accelerator.is_main_process and (metrics or current == stop_step):
            details = ", ".join(
                f"{k}={v:.2e}" if k.startswith("lr/") else f"{k}={v:.4f}"
                for k, v in metrics.items()
            )
            if log_metrics or current == stop_step:
                print(tqdm.format_meter(
                    current, stop_step, time.monotonic() - start_time, initial=start_step,
                    prefix=f"Total Steps {stop_step}", postfix=details,
                ), flush=True)
            else:
                print(f"[Eval] Step {current}: {details}", flush=True)

    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    train(utils.load_config())
