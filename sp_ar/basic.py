import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from torch.amp import autocast


class Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, init_weight=1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        weight = nn.init.trunc_normal_(torch.empty(out_features, in_features), std=0.02)
        self.weight = nn.Parameter(weight * init_weight)
        self.bias = None
        if bias:
            # Preserve seeded model initialization, including the draw for the zero bias.
            bias_values = nn.init.trunc_normal_(torch.empty(out_features), std=0.02)
            self.bias = nn.Parameter(bias_values * 0)

    def forward(self, x):
        x = x @ self.weight.to(device=x.device, dtype=x.dtype).t()
        if self.bias is not None:
            x = x.add_(self.bias.to(device=x.device, dtype=x.dtype))
        return x


class AdaRMSNorm(nn.Module):
    def __init__(self, dim, cond_dim=None):
        super().__init__()
        self.scale = dim**0.5
        self.affine = Linear(cond_dim, dim, init_weight=1e-5) if cond_dim is not None else None
        if self.affine is None:
            self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x, cond_emb=None):
        with torch.amp.autocast("cuda", enabled=False):
            output = F.normalize(x.float(), dim=-1) * self.scale
        weight = (
            self.affine(cond_emb).unsqueeze(1) if self.affine is not None else self.weight
        )
        return (output * (1.0 + weight.to(output))).type_as(x)


@autocast("cuda", enabled=False)
def rotary_embedding(ids, theta, axes_dim):
    axes = [rope(ids[..., axis], width, theta) for axis, width in enumerate(axes_dim)]
    return torch.cat(axes, dim=-3).unsqueeze(1)


@autocast("cuda", enabled=False)
def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    pos = pos.float().unsqueeze(0)
    scale = torch.arange(0, dim, 2, dtype=pos.dtype, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1
    )
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def apply_rope(x, freqs_cis):
    """Apply RoPE to ``x`` ``[B, H, L, D]`` using ``freqs_cis`` ``[*, 1, S, D/2, 2, 2]``."""
    b, h, l, d = x.shape
    x_dtype = x.dtype
    x_float = x.float().reshape(b, h, l, d // 2, 2)
    freqs = freqs_cis.to(device=x.device, dtype=x_float.dtype)
    # Matrix-vector multiply using columns: y = M[...,0]*x0 + M[...,1]*x1
    x0 = x_float[..., 0]
    x1 = x_float[..., 1]
    x_out = freqs[..., 0] * x0.unsqueeze(-1) + freqs[..., 1] * x1.unsqueeze(
        -1
    )  # (..., 2)
    return x_out.reshape(b, h, l, d).to(dtype=x_dtype)


class FFN(nn.Module):
    def __init__(self, in_features, hidden_features, bias):
        super().__init__()
        self.fc1 = Linear(in_features, 2 * hidden_features, bias=bias)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = Linear(hidden_features, in_features, bias=bias)

    def forward(self, x):
        gate, value = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(self.act(value) * gate)


class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        head_dim = embed_dim // num_heads
        self.q_norm = AdaRMSNorm(head_dim)
        self.k_norm = AdaRMSNorm(head_dim)

        self.to_q = Linear(embed_dim, embed_dim, bias=False)
        self.to_kv = Linear(embed_dim, embed_dim * 2, bias=False)

        self.proj = Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, x, *, attn_bias, pe, cache_kv=False, past_kvs=None):
        B, L, _ = x.shape
        q = rearrange(self.to_q(x), "b l (h d) -> b h l d", h=self.num_heads)
        k, v = rearrange(self.to_kv(x), "b l (k h d) -> k b h l d", k=2, h=self.num_heads)
        q = apply_rope(self.q_norm(q), pe)
        k = apply_rope(self.k_norm(k), pe)

        if past_kvs is not None:
            past_keys, past_values = past_kvs
            k = torch.cat((past_keys, k), dim=2)
            v = torch.cat((past_values, v), dim=2)

        if attn_bias.shape[-2:] != (L, k.shape[2]):
            raise ValueError(
                f"attn_bias shape {attn_bias.shape[-2:]} does not match "
                f"query/key lengths {(L, k.shape[2])}"
            )
        attn_bias = attn_bias.unsqueeze(1).expand(B, self.num_heads, -1, -1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
        )
        out = self.proj(out.transpose(1, 2).reshape(B, L, -1))
        return (out, (k, v)) if cache_kv else out


class TransformerLayer(nn.Module):
    def __init__(self, embed_dim, cond_dim, num_heads, mlp_ratio, bias):
        super().__init__()
        self.adaln_1 = AdaRMSNorm(embed_dim, cond_dim)
        self.attn1 = Attention(embed_dim, num_heads, bias)
        self.gate1 = Linear(cond_dim, embed_dim, bias=bias, init_weight=1e-5)

        self.adaln_mlp = AdaRMSNorm(embed_dim, cond_dim)
        self.ffn = FFN(embed_dim, round(embed_dim * mlp_ratio), bias)
        self.gate_mlp = Linear(cond_dim, embed_dim, bias=bias, init_weight=1e-5)

    def forward(
        self, x, cond_emb, *, attn_mask, pe, cache_kv=False, past_kvs=None
    ):
        attn_out = self.attn1(
            self.adaln_1(x, cond_emb),
            attn_bias=attn_mask,
            cache_kv=cache_kv,
            past_kvs=past_kvs,
            pe=pe,
        )
        if cache_kv:
            attn_out, new_kvs = attn_out
        gate1 = self.gate1(cond_emb).unsqueeze(1)
        x = x + gate1 * attn_out
        gate_mlp = self.gate_mlp(cond_emb).unsqueeze(1)
        x = x + gate_mlp * self.ffn(self.adaln_mlp(x, cond_emb))

        return (x, new_kvs) if cache_kv else x


class Transformer(nn.Module):
    def __init__(self, config, role):
        super().__init__()
        spec = config[role]
        self.role = role
        dim = spec.dim
        cond_dim = spec.cond_dim
        is_ar = role == "ARModel"
        is_encoder = role == "Encoder"
        self.axes_dim = (24, 20, 20) if is_ar else (20, 20, 24)
        if dim != spec.heads * sum(self.axes_dim):
            raise ValueError(f"{role} requires a 64-dimensional attention head for RoPE")
        mlp_ratio = 11 / 4 if is_ar else 8 / 3
        bias = not is_ar
        self.layers = nn.ModuleList(
            TransformerLayer(
                embed_dim=dim,
                cond_dim=cond_dim,
                num_heads=spec.heads,
                mlp_ratio=mlp_ratio,
                bias=bias,
            )
            for _ in range(spec.layer_num)
        )

        self.out_norm = None
        self.out = None
        if not is_encoder:
            self.out_norm = AdaRMSNorm(dim, cond_dim)
            if role == "Decoder":
                self.out = Linear(dim, config.patch_dim, init_weight=1e-5)
            else:
                self.out = Linear(dim, config.Quantizer.codebook_size, bias=False)

        self.cond_proj = nn.Sequential(
            Linear(spec.cond_input_dim, cond_dim),
            AdaRMSNorm(cond_dim),
            nn.GELU(approximate="tanh"),
        )

        if not is_ar:
            if is_encoder:
                input_dim, query_length = config.patch_dim, config.z_len
            else:
                input_dim, query_length = config.z_dim, config.x_len
            self.input_layer = Linear(input_dim, dim)
            self.learnable_query = nn.Parameter(torch.empty(1, query_length, dim))
            nn.init.trunc_normal_(self.learnable_query, std=0.02)

    def _input_and_positions(self, x, past_kvs):
        if self.role == "ARModel":
            start = past_kvs[0][0].shape[2] if past_kvs is not None else 0
            positions = torch.arange(start, start + x.size(1), device=x.device)
            zeros = torch.zeros_like(positions)
            ids = torch.stack((positions, zeros, zeros), dim=-1).float()
            return x, rotary_embedding(ids, 10000, self.axes_dim)

        x = self.input_layer(x)
        queries = self.learnable_query.expand(x.size(0), -1, -1)
        patches_first = self.role == "Encoder"
        if patches_first:
            patch_count, latent_count = x.size(1), queries.size(1)
        else:
            latent_count, patch_count = x.size(1), queries.size(1)
        side = math.isqrt(patch_count)
        patches = torch.arange(patch_count, device=x.device)
        patch_ids = torch.stack((patches // side, patches % side, torch.zeros_like(patches)), dim=-1)
        latents = torch.arange(latent_count, device=x.device)
        zeros = torch.zeros_like(latents)
        latent_ids = torch.stack((zeros, zeros, latents), dim=-1)
        patch_pe = rotary_embedding(patch_ids, 2000, self.axes_dim)
        latent_pe = rotary_embedding(latent_ids, 10000, self.axes_dim)
        positions = (patch_pe, latent_pe) if patches_first else (latent_pe, patch_pe)
        return torch.cat((x, queries), dim=1), torch.cat(positions, dim=2)

    def forward(
        self, x, condition, *, attn_mask, cache_kv=False, past_kvs=None,
        return_hidden_layer=None, readout_length: int | None = None,
    ):
        """Return the readout, optional KV cache, and optional intermediate hidden state.

        readout_length selects trailing positions after the last transformer layer.
        """
        x, pe = self._input_and_positions(x, past_kvs)
        cond_emb = self.cond_proj(condition)

        kv_caches = [] if cache_kv else None
        hidden_state = None
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                cond_emb,
                attn_mask=attn_mask,
                cache_kv=cache_kv,
                past_kvs=past_kvs[i] if past_kvs is not None else None,
                pe=pe,
            )
            if cache_kv:
                x, new_kvs = x
                kv_caches.append(new_kvs)
            if i == return_hidden_layer:
                hidden_state = x

        if readout_length is not None:
            x = x[:, -readout_length:]
        return self.readout(x, cond_emb), kv_caches, hidden_state

    def readout(self, hidden, cond_emb):
        """Apply the output layers in FP32."""
        with torch.amp.autocast("cuda", enabled=False):
            hidden = hidden.float()
            if self.out is not None:
                hidden = self.out_norm(hidden, cond_emb.float())
                hidden = self.out(hidden)
        return hidden
