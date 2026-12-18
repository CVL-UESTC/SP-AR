"""Replay a spatial-pyramid rollout with hard forward codes and full-codebook gradients."""

import torch
import torch.nn.functional as F

from sp_ar.utils import unpatchify, unwrap_model


class _HardCodes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, sampled_tokens, codebook):
        probabilities = logits.float().flatten(0, -2).softmax(dim=-1)
        ctx.save_for_backward(probabilities, codebook)
        ctx.logits_dtype = logits.dtype
        return F.embedding(sampled_tokens, codebook)

    @staticmethod
    def backward(ctx, grad_output):
        probabilities, codebook = ctx.saved_tensors
        grad_codes = grad_output.float().flatten(0, -2)
        grad_logits = torch.empty_like(probabilities, dtype=ctx.logits_dtype)
        # Limit temporary storage for 16,384-way softmax gradients.
        for begin in range(0, len(grad_codes), 256):
            rows = slice(begin, begin + 256)
            scores = grad_codes[rows] @ codebook.T
            probs = probabilities[rows]
            grad_logits[rows] = probs * (scores - (probs * scores).sum(dim=1, keepdim=True))
        return grad_logits.reshape(*grad_output.shape[:-1], -1), None, None


def replay_cfg_logits(model, sampled_tokens, labels, config):
    """Teacher-force the sampled tokens with the rollout's class and AUX guidance."""
    raw = unwrap_model(model)
    cfg = config.cfg
    if cfg != 0:
        null_labels = raw.uncond_ar_labels.expand_as(labels)
        labels = torch.cat([labels, null_labels])
        sampled_tokens = torch.cat([sampled_tokens, sampled_tokens])
    output = model(idx=sampled_tokens, labels=labels)
    logits = raw._apply_aux_guidance(output.logits, output.aux_logits, config.ar_aux_sampling_weight)
    if cfg == 0:
        return logits
    conditional, unconditional = logits.chunk(2)
    # Use the logits dtype for the scale, matching the original replay arithmetic.
    scale = logits.new_tensor(cfg)
    return scale * conditional + (1 - scale) * unconditional


def straight_through_decode(logits, sampled_tokens, normalized_codebook, decoder, labels, config):
    codes = _HardCodes.apply(logits, sampled_tokens, normalized_codebook)
    return unpatchify(decoder(codes, labels), config.image_size, config.patch_size)
