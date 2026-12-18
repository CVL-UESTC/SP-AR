"""Batch-level reconstruction metrics shared by training and export."""

import torch

from torchmetrics.functional.image import (
    peak_signal_noise_ratio as calc_psnr,
    structural_similarity_index_measure as calc_ssim,
)


def calc_batch_reconstruction_metrics(img, img_hat, lpips):
    """Preserve the training evaluator's input domains and batch reductions."""
    img = img.to(dtype=torch.float32)
    img_hat = img_hat.to(dtype=torch.float32)
    img01 = ((img + 1.0) * 0.5).clamp(0.0, 1.0)
    img_hat01 = ((img_hat + 1.0) * 0.5).clamp(0.0, 1.0)
    psnr = calc_psnr(img_hat01, img01, data_range=1.0).float()
    ssim = calc_ssim(img_hat01, img01, data_range=1.0).float()
    return lpips(img, img_hat).mean(), ssim, psnr


class TrainingMetricAccumulator:
    """Sum batch means and count batches, including ranks with no images."""

    def __init__(self, device):
        self.state = torch.zeros(4, dtype=torch.float32, device=device)

    @torch.no_grad()
    def update(self, img, img_hat, lpips):
        if img.shape[0] == 0:
            return
        values = calc_batch_reconstruction_metrics(img, img_hat, lpips)
        self.state[:3] += torch.stack(values)
        self.state[3] += 1

    @staticmethod
    def from_tensor(state):
        if state[3].item() <= 0:
            raise ValueError("Cannot compute reconstruction metrics without any batches")
        lpips, ssim, psnr = (state[:3] / state[3]).detach().cpu().tolist()
        return {"lpips": lpips, "ssim": ssim, "psnr": psnr}


def reconstruction_batch_indices(total, batch_size, num_processes, process_index):
    """Shard contiguous batches like the trainer, without duplicate padding.

For a dataset divisible by the global batch, grouping matches the training
evaluator. Unlike its padded loader, export visits every real image once.
"""
    if total < 0 or batch_size <= 0 or num_processes <= 0:
        raise ValueError("Dataset size must be non-negative; batch/process counts positive")
    if not 0 <= process_index < num_processes:
        raise ValueError("process_index must be within [0, num_processes)")
    return [
        index
        for start in range(process_index * batch_size, total, batch_size * num_processes)
        for index in range(start, min(start + batch_size, total))
    ]
