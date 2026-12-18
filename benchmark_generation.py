#!/usr/bin/env python3
"""Time single-GPU AR sampling and image decoding with randomly initialized SP-AR weights."""

import argparse
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F

from fdpt.runtime import hard_decode
from sp_ar.decoder import Decoder
from sp_ar.encoder import VectorQuantizer
from sp_ar.model_ar import ARModel
from sp_ar.utils import load_model_config

AR_SIZES = {"SPAR-B-256": "base", "SPAR-L-256": "xlarge", "SPAR-B-512": "base"}


def model_config(model):
    root = Path(__file__).resolve().parent / "configs"
    paths = (
        "default.yaml", "ar/_defaults.yaml", f"ar/{AR_SIZES[model]}.yaml",
        "tokenizer/1d_spatial_pyramid.yaml", f"experiments/{model}.yaml",
    )
    return load_model_config(",".join(str(root / path) for path in paths), [])


def cuda_time():
    torch.cuda.synchronize()
    return perf_counter()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", choices=AR_SIZES, default="SPAR-B-256", help="Public model configuration.")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16",
                        help="Use BF16 autocast or full FP32 with TF32 disabled.")
    parser.add_argument("--batch-size", type=int, default=16, help="Images per batch on one GPU.")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed batches.")
    parser.add_argument("--repeats", type=int, default=3, help="Timed batches.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("batch size and repeats must be positive, and warmup must be nonnegative")

    config = model_config(args.model)
    torch.manual_seed(config.seed)
    use_bf16 = args.precision == "bf16"
    allow_tf32 = use_bf16 and config.use_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = True
    quantizer = VectorQuantizer(**config.Quantizer).eval().cuda()
    decoder = Decoder(config).eval().cuda()
    ar = ARModel(config).eval().cuda()
    class_ids = torch.arange(args.batch_size, device="cuda") % (config.num_classes - 1)
    labels = F.one_hot(class_ids, config.num_classes).float()

    print(f"{args.model} | {torch.cuda.get_device_name()} | {args.precision.upper()} | CFG={config.cfg} | "
          f"batch={args.batch_size} | warmup={args.warmup} | repeats={args.repeats}")
    components = (("AR", ar), ("quantizer", quantizer), ("decoder", decoder))
    counts = [f"{name}={sum(p.numel() for p in module.parameters()):,}" for name, module in components]
    print("parameters: " + ", ".join(counts))

    @torch.inference_mode()
    def measure_batch(show_shapes=False):
        start = cuda_time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            tokens = ar.sampling(
                labels, cfg=config.cfg, ar_aux_sampling_weight=config.ar_aux_sampling_weight,
            )
        sampled = cuda_time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            images = hard_decode(quantizer, decoder, tokens, labels, config)
        finished = cuda_time()
        if show_shapes:
            print(f"output: tokens={tuple(tokens.shape)}, images={tuple(images.shape)}")
        return sampled - start, finished - sampled, finished - start

    for _ in range(args.warmup):
        measure_batch()
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for repeat in range(1, args.repeats + 1):
        ar_time, decode_time, total = measure_batch(show_shapes=repeat == 1)
        timings.append((ar_time, decode_time, total))
        print(f"repeat {repeat}/{args.repeats}: AR={ar_time:.4f}s, "
              f"decode={decode_time:.4f}s, total={total:.4f}s")

    median_ar, median_decode, median_total = map(median, zip(*timings))
    print(f"median batch {args.batch_size}: AR={median_ar:.4f}s, "
          f"decode+unpatchify={median_decode:.4f}s, total={median_total:.4f}s")
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    print(f"throughput={args.batch_size / median_total:.3f} images/s, peak allocated={peak_gib:.2f} GiB")
    estimated_minutes = math.ceil(50_000 / args.batch_size) * median_total / 60
    print(f"estimated 50K={estimated_minutes:.1f} min")


if __name__ == "__main__":
    main()
