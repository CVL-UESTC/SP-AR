import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sp_ar.basic import AdaRMSNorm, Linear, Transformer
from sp_ar.spatial_pyramid_masks import build_ar_latent_mask


@dataclass
class AROutput:
    logits: Tensor
    aux_logits: Tensor | None = None


def validate_aux_sampling_weight(weight, aux_layer):
    weight = float(weight)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("ar_aux_sampling_weight must be finite and >= 0")
    if weight != 1.0 and aux_layer is None:
        raise RuntimeError("ar_aux_sampling_weight != 1 requires an AR auxiliary head")
    return weight


class ARModel(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.stage_lengths = tuple(config.Encoder.spatial_pyramid_token_counts)
        ar_config = config["ARModel"]

        self.num_classes = ar_config.cond_input_dim
        vocab_size = config.Quantizer.codebook_size
        self.bos_emb = nn.Embedding(self.num_classes, ar_config.dim)
        nn.init.trunc_normal_(self.bos_emb.weight, std=0.02)

        self.token_emb = nn.Embedding(vocab_size, ar_config["dim"])
        nn.init.trunc_normal_(self.token_emb.weight, std=0.02)

        self.parallel_query_emb = nn.Parameter(torch.empty(1, 1, ar_config["dim"]))
        nn.init.trunc_normal_(self.parallel_query_emb, std=0.02)

        self.ar_model = Transformer(config, "ARModel")

        self.ar_aux_layer = config.get("ar_aux_layer")
        self.ar_aux_norm = None
        self.ar_aux_head = None
        if self.ar_aux_layer is not None:
            self.ar_aux_layer = int(self.ar_aux_layer)
            if not 0 <= self.ar_aux_layer < len(self.ar_model.layers):
                raise ValueError("ar_aux_layer must index an AR layer")
            self.ar_aux_norm = AdaRMSNorm(ar_config.dim)
            self.ar_aux_head = Linear(ar_config.dim, vocab_size, bias=False)
            with torch.no_grad():
                self.ar_aux_head.weight.copy_(self.ar_model.out.weight)

        self.max_length = sum(self.stage_lengths)

        uncond_idx = self.num_classes - 1
        self.register_buffer(
            "uncond_ar_labels",
            F.one_hot(
                torch.tensor([uncond_idx], dtype=torch.long),
                num_classes=self.num_classes,
            ).float(),
        )

        # BOS is the first position of the causal global stage.
        global_length, *local_lengths = self.stage_lengths
        mask = build_ar_latent_mask([1 + global_length, *local_lengths])
        self.register_buffer("stage_attn_mask", mask, persistent=False)

    def _bos_and_model_labels(self, labels, *, use_cfg=False):
        # Class information enters through BOS. The transformer always sees the null condition.
        null = self.uncond_ar_labels.to(labels)
        if use_cfg:
            labels = torch.cat((labels, null.expand_as(labels)))
        bos = self.bos_emb(labels.argmax(dim=1)).unsqueeze(1)
        return bos, null.expand_as(labels)

    def _project_aux_hidden_to_logits(self, hidden):
        with torch.amp.autocast("cuda", enabled=False):
            hidden = self.ar_aux_norm(hidden.float())
            return self.ar_aux_head(hidden)

    @staticmethod
    def _apply_aux_guidance(final_logits, aux_logits, weight):
        if weight == 1.0:
            return final_logits
        return aux_logits + weight * (final_logits - aux_logits)

    def forward(
        self,
        idx=None,
        labels=None,
        *,
        token_emb=None,
    ) -> AROutput:
        if token_emb is None:
            if idx is None:
                raise ValueError("ARModel.forward requires either idx or token_emb")
            token_emb = self.token_emb(idx)
        if token_emb.shape[1] != self.max_length:
            raise ValueError(
                f"Staged AR expects {self.max_length} tokens, got {token_emb.shape[1]}"
            )

        if labels is None:
            labels = self.uncond_ar_labels.expand(token_emb.size(0), -1)
        bos, model_labels = self._bos_and_model_labels(labels)
        logits_by_stage = []
        aux_logits_by_stage = []
        start = 0
        for stage_idx, length in enumerate(self.stage_lengths):
            if stage_idx == 0:
                block_input = torch.cat([bos, token_emb[:, : length - 1]], dim=1)
            else:
                query_emb = self.parallel_query_emb.expand(token_emb.size(0), length, -1).to(
                    device=token_emb.device, dtype=token_emb.dtype
                )
                block_input = torch.cat([bos, token_emb[:, :start], query_emb], dim=1)
            seq_len = block_input.size(1)
            attn_mask = self.stage_attn_mask[:, :seq_len, :seq_len].to(token_emb)
            out, _, aux_hidden = self.ar_model(
                block_input, model_labels, attn_mask=attn_mask, return_hidden_layer=self.ar_aux_layer,
                readout_length=length,
            )
            logits_by_stage.append(out)
            if aux_hidden is not None:
                aux_logits_by_stage.append(
                    self._project_aux_hidden_to_logits(aux_hidden[:, -length:])
                )
            start += length

        logits = torch.cat(logits_by_stage, dim=1)
        aux_logits = torch.cat(aux_logits_by_stage, dim=1) if aux_logits_by_stage else None
        return AROutput(logits=logits, aux_logits=aux_logits)

    def _stage_sampling_chunks(self):
        """Yield (stage, token count) for each autoregressive sampling step."""
        for _ in range(self.stage_lengths[0]):
            yield 0, 1
        yield from enumerate(self.stage_lengths[1:], start=1)

    @staticmethod
    def _trim_kv_cache(kv_cache, length):
        return [
            (
                keys[:, :, :length].contiguous(),
                values[:, :, :length].contiguous(),
            )
            for keys, values in kv_cache
        ]

    def _sample_tokens(self, logits, aux_hidden, cfg, ar_aux_sampling_weight, topK, topP):
        aux_logits = (
            self._project_aux_hidden_to_logits(aux_hidden[:, -logits.size(1):])
            if aux_hidden is not None
            else None
        )
        logits = self._apply_aux_guidance(logits, aux_logits, ar_aux_sampling_weight)
        if cfg > 0:
            cond_logits, uncond_logits = logits.chunk(2, dim=0)
            logits = cfg * cond_logits + (1 - cfg) * uncond_logits
        if topK > 0:
            values, indices = logits.topk(topK, dim=-1)
            logits = torch.full_like(logits, -torch.inf).scatter_(-1, indices, values)
        if 0 < topP < 1:
            sorted_logits, indices = logits.sort(dim=-1, descending=True)
            above_p = sorted_logits.softmax(dim=-1).cumsum(dim=-1) > topP
            # Keep the first token that takes cumulative probability above topP.
            remove = F.pad(above_p[..., :-1], (1, 0), value=False)
            sorted_logits.masked_fill_(remove, -torch.inf)
            logits = torch.empty_like(logits).scatter_(-1, indices, sorted_logits)
        probs = F.softmax(logits.float(), dim=-1)
        return torch.multinomial(probs.flatten(0, 1), 1).view(logits.shape[:2])

    @torch.no_grad()
    @torch._dynamo.disable
    def sampling(
        self,
        labels,
        *,
        cfg,
        cache_kv=True,
        ar_aux_sampling_weight=1.0,
        topK: int = 0,
        topP: float = 0.0,
    ):
        if type(topK) is not int or not 0 <= topK <= self.token_emb.num_embeddings:
            raise ValueError(f"topK must be an integer from 0 to {self.token_emb.num_embeddings}")
        if not 0 <= topP <= 1:
            raise ValueError("topP must be between 0 and 1")
        ar_aux_sampling_weight = validate_aux_sampling_weight(
            ar_aux_sampling_weight, self.ar_aux_layer
        )
        use_cfg = cfg > 0
        aux_layer = self.ar_aux_layer if ar_aux_sampling_weight != 1.0 else None
        bos, model_labels = self._bos_and_model_labels(labels, use_cfg=use_cfg)
        prefix = bos
        past_kvs = None
        sampled = []
        start = 0
        for stage_idx, length in self._stage_sampling_chunks():
            model_input = prefix
            if stage_idx > 0:
                queries = self.parallel_query_emb.expand(prefix.size(0), length, -1).to(bos)
                model_input = torch.cat([prefix, queries], dim=1)

            past_len = past_kvs[0][0].shape[2] if past_kvs is not None else 0
            total_len = past_len + model_input.size(1)
            attn_mask = self.stage_attn_mask[:, past_len:total_len, :total_len].to(bos)
            logits, past_kvs, aux_hidden = self.ar_model(
                model_input,
                model_labels,
                attn_mask=attn_mask,
                cache_kv=cache_kv,
                past_kvs=past_kvs,
                return_hidden_layer=aux_layer,
                readout_length=length,
            )
            next_ids = self._sample_tokens(
                logits, aux_hidden, cfg, ar_aux_sampling_weight, topK, topP,
            )
            sampled.append(next_ids)
            start += length
            if start == self.max_length:
                break

            next_emb = self.token_emb(next_ids)
            if use_cfg:
                next_emb = torch.cat([next_emb, next_emb], dim=0)
            if cache_kv:
                # Later levels may read sampled tokens, never the placeholder queries.
                if stage_idx > 0:
                    past_kvs = self._trim_kv_cache(past_kvs, total_len - length)
                prefix = next_emb
            else:
                prefix = torch.cat([prefix, next_emb], dim=1)

        return torch.cat(sampled, dim=1)
