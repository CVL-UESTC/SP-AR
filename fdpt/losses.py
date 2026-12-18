"""Differentiable Fréchet-distance primitives used by FDPT.

This adapts the Apache-2.0 FDPT-AR reference implementation to this project.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist


def diff_all_gather(tensor: torch.Tensor) -> torch.Tensor:
    """Gather features in rank order, keeping the local slice connected to autograd."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return tensor
    tensor = tensor.contiguous()
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    gathered[dist.get_rank()] = tensor
    return torch.cat(gathered, dim=0)


def load_reference_stats(path: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(path) as data:
        return (
            torch.as_tensor(data["mu"], device=device, dtype=torch.float64),
            torch.as_tensor(data["sigma"], device=device, dtype=torch.float64),
        )


def precompute_sigma_ref_sqrt(sigma_ref: torch.Tensor) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(sigma_ref)
    return (vectors * values.clamp_min(0).sqrt()) @ vectors.T


def compute_frechet_distance_loss(
    mu_ref: torch.Tensor,
    sigma_ref: torch.Tensor,
    *,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    sigma_ref_sqrt: torch.Tensor | None = None,
) -> torch.Tensor:
    dtype = sigma.dtype
    mu_ref = mu_ref.to(dtype=dtype)
    sigma_ref = sigma_ref.to(dtype=dtype)
    if sigma_ref_sqrt is None:
        sigma_ref_sqrt = precompute_sigma_ref_sqrt(sigma_ref)
    else:
        sigma_ref_sqrt = sigma_ref_sqrt.to(dtype=dtype)
    product = sigma_ref_sqrt @ sigma @ sigma_ref_sqrt
    product = 0.5 * (product + product.T)
    trace_covmean = torch.linalg.eigvalsh(product).clamp_min(0).sqrt().sum()
    mean_term = (mu - mu_ref).square().sum()
    covariance_term = sigma.diagonal().sum() + sigma_ref.diagonal().sum() - 2 * trace_covmean
    return (mean_term + covariance_term).float()
