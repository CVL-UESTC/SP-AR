from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.amp import autocast

from sp_ar.basic import Linear, Transformer
from sp_ar.spatial_pyramid_masks import build_encoder_mask


@dataclass
class VQLossDetail:
    quant_loss: Tensor
    entropy_loss: Tensor | None = None
    sample_entropy: Tensor | None = None
    batch_entropy: Tensor | None = None
    l2norm_z: Tensor | None = None
    l2norm_code: Tensor | None = None


@dataclass
class EncoderOutput:
    quant: Tensor
    indices: Tensor
    one_hot: Tensor
    vq_loss: VQLossDetail


class Encoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.z_len = int(config["z_len"])
        self.x_len = int(config["x_len"])
        encoder_config = config["Encoder"]
        encoder_mask = build_encoder_mask(
            self.x_len,
            encoder_config.spatial_pyramid_token_counts,
            encoder_config.spatial_pyramid_grids,
        )
        self.enc = Transformer(config, "Encoder")
        self.register_buffer("spatial_pyramid_attn_mask", encoder_mask, persistent=False)
        self.quantizer = VectorQuantizer(**config["Quantizer"])

    def forward(self, x, labels, *, quant_only=False, log_metrics=False) -> EncoderOutput | Tensor:
        h, _, _ = self.enc(
            x, labels, attn_mask=self.spatial_pyramid_attn_mask.to(x), readout_length=self.z_len,
        )
        return self.quantizer(h, quant_only=quant_only, log_metrics=log_metrics)


class VectorQuantizer(nn.Module):
    """Select normalized SimVQ embeddings with a straight-through gradient."""

    def __init__(self, codebook_size, dim, z_dim, length, vq_beta=0.25):
        super().__init__()
        self.codebook_size = codebook_size
        self.vq_beta = vq_beta
        self.proj_in = Linear(dim, z_dim)
        self.embedding = nn.Embedding(codebook_size, z_dim)
        nn.init.normal_(self.embedding.weight, std=z_dim**-0.5)
        # The published encoder checkpoints contain this all-zero buffer.
        self.register_buffer("pos_select_mask", torch.zeros(int(length), codebook_size))

    def normalized_codebook(self):
        return F.normalize(self.embedding.weight.float(), dim=-1)

    @autocast("cuda", enabled=False)
    def forward(self, x, *, quant_only=False, log_metrics=False) -> EncoderOutput | Tensor:
        z = self.proj_in(x.float())
        z_normed = F.normalize(z, dim=-1)
        codebook_normed = self.normalized_codebook()

        logits = torch.einsum("bld,nd->bln", z_normed, codebook_normed)
        prob = F.softmax(logits, dim=-1)
        indices = prob.argmax(dim=-1)
        quant = codebook_normed[indices]
        quant_ste = z_normed + (quant - z_normed).detach()
        if quant_only:
            return quant_ste

        # The AR loss can backpropagate through token assignments to the encoder.
        hard = F.one_hot(indices, self.codebook_size).to(z)
        one_hot = prob + (hard - prob).detach()
        quant_loss = (
            self.vq_beta * (quant.detach() - z_normed).pow(2).mean()
            + (quant - z_normed.detach()).pow(2).mean()
        )
        vq_loss = VQLossDetail(quant_loss=quant_loss)
        if log_metrics:
            with torch.no_grad():
                vq_loss.sample_entropy, vq_loss.batch_entropy, vq_loss.entropy_loss = compute_entropy_loss(
                    logits.reshape(-1, self.codebook_size)
                )
                vq_loss.l2norm_z = torch.norm(z_normed, p=2, dim=-1).mean()
                vq_loss.l2norm_code = torch.norm(codebook_normed, p=2, dim=-1).mean()
        return EncoderOutput(quant=quant_ste, indices=indices, one_hot=one_hot, vq_loss=vq_loss)

    @autocast("cuda", enabled=False)
    def get_codes(self, indices):
        return F.normalize(self.embedding(indices), dim=-1)


def compute_entropy_loss(logits, temperature=0.01, eps=1e-5):
    """MAGVIT entropy loss for a matrix of token-by-code affinities."""
    with torch.amp.autocast("cuda", enabled=False):
        scaled_logits = logits.float() / temperature
        probs = F.softmax(scaled_logits, -1)
        log_probs = F.log_softmax(scaled_logits + eps, -1)
    probs = probs.to(logits.dtype)
    log_probs = log_probs.to(logits.dtype)

    avg_probs = probs.mean(dim=0)
    avg_entropy = -torch.sum(avg_probs * torch.log(avg_probs + eps))

    sample_entropy = -torch.sum(torch.nan_to_num(probs * log_probs, nan=0.0), -1)
    sample_entropy = torch.mean(sample_entropy)

    return sample_entropy, avg_entropy, sample_entropy - avg_entropy
