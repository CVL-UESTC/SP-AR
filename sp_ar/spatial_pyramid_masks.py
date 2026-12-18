"""Static additive attention masks for 1D spatial-pyramid models."""

import math

import torch


def _nested_group_ids(count, grid, parent_grid):
    if count <= 0 or grid <= 0:
        raise ValueError("Spatial pyramid token counts and grids must be positive")
    group_count = grid * grid
    if count % group_count:
        raise ValueError(f"Spatial pyramid count={count} must be divisible by grid^2={group_count}")
    if grid % parent_grid:
        raise ValueError(f"Spatial pyramid grid={grid} must be divisible by its parent grid={parent_grid}")

    children_per_side = grid // parent_grid
    groups = torch.arange(group_count, device="cpu").reshape(
        parent_grid, children_per_side, parent_grid, children_per_side
    )
    # (parent_y, child_y, parent_x, child_x) -> keep each parent's children together.
    group_order = groups.transpose(1, 2).flatten()
    return group_order.repeat_interleave(count // group_count)


def _patch_group_ids(patch_length, grid):
    side = math.isqrt(patch_length)
    if side % grid:
        raise ValueError(f"Spatial pyramid grid={grid} must divide patch side={side}")
    cell = side // grid
    idx = torch.arange(patch_length, device="cpu")
    return (idx // side // cell) * grid + (idx % side // cell)


def _latent_patch_visibility(token_counts, grids, patch_length):
    """Return a [latent, patch] matrix of positions in the same spatial group."""
    levels = []
    parent_grid = 1
    for count, grid in zip(token_counts, grids, strict=True):
        latent_groups = _nested_group_ids(count, grid, parent_grid)
        patch_groups = _patch_group_ids(patch_length, grid)
        levels.append(latent_groups[:, None] == patch_groups[None, :])
        parent_grid = grid
    return torch.cat(levels, dim=0)


def build_ar_latent_mask(stage_lengths):
    """Global tokens are causal. Each Local level sees its whole level and all earlier tokens."""
    total = sum(stage_lengths)
    mask = torch.full((1, total, total), float("-inf"), device="cpu", dtype=torch.float32)
    start = stage_lengths[0]
    mask[:, :start, :start].triu_(diagonal=1)
    for length in stage_lengths[1:]:
        end = start + length
        mask[:, start:end, :end] = 0
        start = end
    return mask


def build_encoder_mask(patch_length, token_counts, grids):
    """Build Encoder attention over ``[patch tokens, latent queries]``."""
    visible = _latent_patch_visibility(token_counts, grids, patch_length)
    total = patch_length + visible.shape[0]
    mask = torch.zeros(1, total, total, device="cpu", dtype=torch.float32)
    mask[:, patch_length:, :patch_length].masked_fill_(~visible, float("-inf"))

    mask[:, patch_length:, patch_length:] = build_ar_latent_mask(token_counts)
    return mask


def build_decoder_mask(token_counts, grids, patch_length):
    """Build Decoder attention over ``[latent tokens, patch queries]``."""
    visible = _latent_patch_visibility(token_counts, grids, patch_length)
    token_length = visible.shape[0]
    total = token_length + patch_length
    mask = torch.zeros(1, total, total, device="cpu", dtype=torch.float32)
    mask[:, token_length:, :token_length].masked_fill_(~visible.T, float("-inf"))
    return mask
