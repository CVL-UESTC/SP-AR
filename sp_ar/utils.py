import argparse
import copy
import os
import random
import shutil
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.distributed as dist
from einops import rearrange
from accelerate import Accelerator
from accelerate.utils import save as accelerate_save
from omegaconf import OmegaConf
from safetensors.torch import load_file
from sp_ar.experiment_tracking import flush_tracking


def resolve_checkpoint_weight_path(ckpt_dir, logical_name: str, required: bool = True) -> Path | None:
    path = Path(ckpt_dir) / f"{logical_name}.safetensors"
    if path.is_file():
        return path
    if required:
        raise FileNotFoundError(f"Missing checkpoint weight: {path}")
    return None


def _checkpoint_state_filenames(component_names):
    """Yield Accelerate and SP-AR filenames in checkpoint registration order."""
    for i, name in enumerate(component_names):
        indexed = "optimizer.bin" if i == 0 else f"optimizer_{i}.bin"
        yield "optimizer", indexed, f"optimizer_{name}.bin"
    for i, name in enumerate(component_names):
        yield "scheduler", f"custom_checkpoint_{i}.pkl", f"scheduler_{name}.pkl"


def register_named_checkpoint_hooks(accelerator: Accelerator, model_names: list[str]):
    """Save/load model weights with explicit component names."""
    def save_hook(models, weights, output_dir):
        output_dir = Path(output_dir)
        for logical_name, state_dict in zip(model_names, weights):
            accelerate_save(
                state_dict,
                output_dir / f"{logical_name}.safetensors",
                save_on_each_node=accelerator.project_configuration.save_on_each_node,
                safe_serialization=True,
            )
        weights.clear()

    def load_hook(models, input_dir):
        input_dir = Path(input_dir)
        named_paths = [input_dir / f"{name}.safetensors" for name in model_names]
        missing = [path.name for path in named_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Named checkpoint weights are incomplete under {input_dir}; missing: {', '.join(missing)}"
            )
        for model, path in zip(models, named_paths):
            state_dict = load_file(str(path))
            model.load_state_dict(state_dict, strict=True)
        models.clear()

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)


def _rename_checkpoint_file(src: Path, dst: Path, kind: str) -> None:
    if not src.exists():
        if not dst.exists():
            raise FileNotFoundError(f"Missing {kind} state: expected {src.name}")
        return
    # Resume can leave a temporary link to the already named checkpoint.
    if dst.exists() and not dst.is_symlink() and src.samefile(dst):
        if src != dst:
            src.unlink()
    else:
        src.replace(dst)


def _stage_link_or_copy(src: Path, dst: Path) -> bool:
    if dst.exists():
        return False
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src.name, dst)
        except OSError:
            shutil.copy2(src, dst)
    return True


def stage_named_checkpoint_state_files_for_load(
    accelerator: Accelerator,
    input_dir,
    component_names: list[str],
) -> list[Path]:
    """Expose named optimizer/scheduler files under Accelerate's indexed names for load_state()."""
    input_dir = Path(input_dir)
    files = list(_checkpoint_state_filenames(component_names))
    # Each rank validates the checkpoint before the main process creates any aliases.
    for _, _, source in files:
        if not (input_dir / source).is_file():
            raise FileNotFoundError(f"Incomplete joint checkpoint: missing {input_dir / source}")

    staged: list[Path] = []
    if accelerator.is_main_process:
        for _, alias, source in files:
            if _stage_link_or_copy(input_dir / source, input_dir / alias):
                staged.append(input_dir / alias)

    accelerator.wait_for_everyone()
    return staged


def cleanup_staged_checkpoint_state_files(
    accelerator: Accelerator,
    staged_paths: list[Path],
):
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        for path in staged_paths:
            try:
                path.unlink(missing_ok=True)
            except Exception as exc:
                print0(f"Warning: failed to remove staged checkpoint file {path}: {exc}")
    accelerator.wait_for_everyone()


def load_model_config(configs: str, overrides: list[str]):
    """Derive token and patch geometry after applying all YAML and CLI overrides."""
    paths = [path.strip() for path in configs.split(",") if path.strip()]
    if not paths:
        raise ValueError("--configs must contain at least one YAML path")
    layers = [OmegaConf.load(path) for path in paths]
    config = OmegaConf.merge(*layers, OmegaConf.from_dotlist(overrides))
    if "patch_size" in config:
        config.patch_dim = config.patch_size ** 2 * config.num_channels
        config.x_len = (config.image_size // config.patch_size) ** 2
    if "Encoder" in config:
        config.z_len = sum(config.Encoder.spatial_pyramid_token_counts)
    return config


def load_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", "--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
    return load_model_config(args.configs, args.overrides)


def autocast_context(device, precision):
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def main_process_result(accelerator, function, *args, **kwargs):
    """Run a shared-filesystem operation on rank zero and propagate its result or error."""
    if accelerator.num_processes == 1:
        return function(*args, **kwargs)

    payload = [None, None]
    if accelerator.is_main_process:
        try:
            payload[0] = function(*args, **kwargs)
        except Exception as exc:
            payload[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(payload, src=0, device=accelerator.device)
    result, error = payload
    if error is not None:
        raise RuntimeError(error)
    return result


def print0(*args, **kwargs):
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = int(os.environ.get("LOCAL_RANK", 0))
    if rank == 0:
        print(*args, **kwargs)


# ============================================================================
# Learning Rate Schedulers
# ============================================================================

def get_linear_schedule_with_warmup_peak(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_peak_steps: int,
    num_training_steps: int,
    *,
    base_lr: float,
    end_lr: float,
):
    """Linear warmup -> flat peak -> linear decay (``base_lr`` -> ``end_lr``)."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        elif current_step < num_warmup_steps + num_peak_steps:
            return 1.0
        else:
            decay_steps = num_training_steps - num_warmup_steps - num_peak_steps
            progress = float(current_step - num_warmup_steps - num_peak_steps) / float(max(1, decay_steps))
            progress = min(progress, 1.0)
            ratio = 1.0 - progress
            return (end_lr + (base_lr - end_lr) * ratio) / base_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def per_process_batch_size(total: int, world_size: int, name: str) -> int:
    total = int(total)
    if total <= 0 or total % world_size:
        raise ValueError(f"{name}={total} must be positive and divisible by {world_size}")
    return total // world_size


def seed_everything(seed):
    """Set python/numpy/torch (CPU+CUDA)/hash seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def make_worker_init_fn(base_seed: int):
    base_seed = int(base_seed) % (2**32)

    def _init(worker_id: int):
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        worker_seed = (base_seed + worker_id + 1000 * rank) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init


class InfiniteIterator(Iterator):
    """Cycle through the shuffled training epochs and restore the next augmented batch."""

    def __init__(self, loader, dl_generator, *, seed, process_index, resume_state):
        self.loader = loader
        self.dl_generator = dl_generator
        self.seed = seed + 1000 * process_index
        self.total_yielded = resume_state["total_yielded"]
        batches_per_epoch = len(loader)
        if not batches_per_epoch:
            raise ValueError("The training dataset must contain at least one full global batch")
        self.epoch, skip = divmod(self.total_yielded, batches_per_epoch)
        if self.total_yielded:
            # Resume within an epoch by replaying from its start, or start the next epoch directly.
            key = "dl_generator" if skip else "dl_generator_current"
            self.dl_generator.set_state(resume_state[key])
        self._start_epoch()
        for _ in range(skip):
            self._next_batch()

    def _start_epoch(self):
        self.loader.set_epoch(self.epoch)
        self._pre_epoch_gen_state = self.dl_generator.get_state()
        self._it = iter(self.loader)
        # Without worker processes, ImageFolder crops and flips use the main process's
        # NumPy generator. Give them an independent, reproducible stream for replay.
        self._numpy_state = None
        if self.loader.num_workers == 0:
            self._numpy_state = np.random.RandomState((self.seed + self.epoch) % 2**32).get_state()

    def _next_batch(self):
        if self._numpy_state is None:
            return next(self._it)
        main_state = np.random.get_state()
        np.random.set_state(self._numpy_state)
        try:
            return next(self._it)
        finally:
            self._numpy_state = np.random.get_state()
            np.random.set_state(main_state)

    def __next__(self):
        try:
            batch = self._next_batch()
        except StopIteration:
            self.epoch += 1
            self._start_epoch()
            batch = self._next_batch()
        self.total_yielded += 1
        return batch

    def checkpoint_state(self):
        return {
            "total_yielded": self.total_yielded,
            "dl_generator": self._pre_epoch_gen_state,
            "dl_generator_current": self.dl_generator.get_state(),
        }


# ============================================================================
# File / Checkpoint Utils
# ============================================================================

def save_training_state(
    accelerator, save_path, extra_state, component_names, **updates
):
    """Save accelerator state + extra state for fully consistent resume."""
    extra_state.update(updates)
    flush_tracking(accelerator)
    accelerator.save_state(save_path)
    if accelerator.is_main_process:
        directory = Path(save_path)
        for kind, indexed, named in _checkpoint_state_filenames(component_names):
            _rename_checkpoint_file(directory / indexed, directory / named, kind)
        torch.save(extra_state, directory / "extra_state.pt")
    accelerator.wait_for_everyone()


# ============================================================================
# Image Processing Utils
# ============================================================================

def patchify(x, patch_size):
    return rearrange(x, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_size, p2=patch_size)


def img_uint8_to_norm(x):
    return x.float() / 127.5 - 1.0


def unpatchify(x, image_size, patch_size):
    return rearrange(
        x, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)',
        p1=patch_size, p2=patch_size, h=image_size // patch_size, w=image_size // patch_size,
    )


def img_denormalize(x):
    return x.clamp(-1, 1) * 0.5 + 0.5


def img_norm_to_uint8(x):
    return torch.clamp(127.5 * x + 128.0, 0, 255).byte()




# ============================================================================
# Training Utils
# ============================================================================

@torch.no_grad()
@torch._dynamo.disable
def unwrap_model(model):
    """Unwrap torch.compile / DDP wrappers to access the raw nn.Module."""
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        model = model._orig_mod if hasattr(model, "_orig_mod") else model.module
    return model


@torch.no_grad()
@torch._dynamo.disable
def ema_update(model, ema_model, ema_rate):
    if ema_model is None:
        return
    for p, ema_p in zip(model.parameters(), ema_model.parameters()):
        ema_p.copy_(p.detach().lerp(ema_p, ema_rate))


def zero_nan_gradients(model):
    for param in model.parameters():
        if param.grad is not None:
            param.grad.nan_to_num_(nan=0.0, posinf=1e5, neginf=-1e5)


def count_attention_ops(m, x, y):
    inp = x[0]
    B, L, C = inp.shape
    linear_macs = 4 * B * L * C * C
    attn_macs = 2 * B * L * L * C
    rope_macs = 6 * B * L * C
    m.total_ops += torch.DoubleTensor([linear_macs + attn_macs + rope_macs])


def print_model_info(model, inputs, device, name):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    try:
        from thop import profile
        from thop.vision.basic_hooks import count_linear
        from sp_ar.basic import Attention, Linear
    except ImportError:
        gflops_str = "N/A (thop not installed)"
    else:
        model_copy = copy.deepcopy(model).to(device).eval()
        inputs_dev = tuple(tensor.to(device) for tensor in inputs)
        try:
            macs, _ = profile(
                model_copy,
                inputs=inputs_dev,
                custom_ops={Linear: count_linear, Attention: count_attention_ops},
                verbose=False,
            )
            gflops_str = f"{macs * 2 / 1e9:.2f}"
        except Exception as e:
            gflops_str = f"N/A (thop failed: {e})"
        del model_copy, inputs_dev
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print0(
        f"[{name}] Params: {total_params/1e6:.2f}M "
        f"(trainable {trainable_params/1e6:.2f}M), GFLOPs: {gflops_str}"
    )


class _SingleSequenceARProfile(torch.nn.Module):
    """Profile one full-sequence transformer pass for the paper's AR GFLOPs."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, idx, labels):
        model = self.model
        bos, model_labels = model._bos_and_model_labels(labels)
        tokens = torch.cat((bos, model.token_emb(idx)), dim=1)
        length = tokens.size(1)
        logits, _, aux_hidden = model.ar_model(
            tokens, model_labels, attn_mask=model.stage_attn_mask[:, :length, :length],
            return_hidden_layer=model.ar_aux_layer,
        )
        aux_logits = model._project_aux_hidden_to_logits(aux_hidden) if aux_hidden is not None else None
        return logits, aux_logits


def print_model_stats(config, device, enc, dec, ar_model):
    x_len = int(config.x_len)
    patch_dim = int(config.patch_dim)
    num_classes = int(config.num_classes)
    z_len = int(config.z_len)
    z_dim = int(config.z_dim)
    codebook_size = int(config.codebook_size)

    x_dummy = torch.randn(1, x_len, patch_dim)
    label_dummy = torch.zeros(1, num_classes)
    print_model_info(enc, (x_dummy, label_dummy), device, "Encoder")

    z_dummy = torch.randn(1, z_len, z_dim)
    print_model_info(dec, (z_dummy, label_dummy), device, "Decoder")

    idx_dummy = torch.randint(0, codebook_size, (1, z_len - 1))
    print_model_info(
        _SingleSequenceARProfile(ar_model), (idx_dummy, label_dummy), device,
        "ARModel (single full-sequence forward)",
    )
