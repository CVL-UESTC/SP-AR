"""EMA population-moment estimator for FDPT."""

from __future__ import annotations

import torch


class FeatureQueue(torch.nn.Module):
    def __init__(self, feat_dim: int, ema_beta: float = 0.999):
        super().__init__()
        self.ema_beta = float(ema_beta)
        if not 0.0 < self.ema_beta < 1.0:
            raise ValueError("fdpt_ema_beta must be in (0, 1)")
        self.register_buffer("mu_ema", torch.zeros(feat_dim, dtype=torch.float64))
        self.register_buffer("m2_ema", torch.zeros(feat_dim, feat_dim, dtype=torch.float64))
        self.register_buffer("init_count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def accumulate_initial(self, features: torch.Tensor) -> None:
        values = features.double()
        self.mu_ema.add_(values.sum(0))
        self.m2_ema.addmm_(values.T, values)
        self.init_count.add_(values.shape[0])

    @torch.no_grad()
    def finalize_initial(self) -> None:
        count = self.init_count.item()
        if count <= 0:
            raise RuntimeError("Cannot initialize an FDPT feature queue without features")
        self.mu_ema.div_(count)
        self.m2_ema.div_(count)

    def build_stats(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        beta = self.ema_beta
        mu = beta * self.mu_ema + (1.0 - beta) * features.mean(0)
        m2 = beta * self.m2_ema + (1.0 - beta) * (features.T @ features) / features.shape[0]
        return mu, m2 - torch.outer(mu, mu)

    @torch.no_grad()
    def update(self, features: torch.Tensor) -> None:
        beta = self.ema_beta
        self.mu_ema.mul_(beta).add_(features.mean(0), alpha=1.0 - beta)
        self.m2_ema.mul_(beta).addmm_(
            features.T, features, alpha=(1.0 - beta) / features.shape[0]
        )

    def current_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mu_ema, self.m2_ema - torch.outer(self.mu_ema, self.mu_ema)
