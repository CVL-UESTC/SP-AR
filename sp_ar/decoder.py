from torch import nn

from sp_ar.basic import Transformer
from sp_ar.spatial_pyramid_masks import build_decoder_mask


class Decoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        decoder_config = config["Decoder"]
        self.output_len = int(config.x_len)
        decoder_mask = build_decoder_mask(
            config.Encoder.spatial_pyramid_token_counts,
            config.Encoder.spatial_pyramid_grids,
            self.output_len,
        )
        self.dec = Transformer(config, "Decoder")
        self.register_buffer("spatial_pyramid_attn_mask", decoder_mask, persistent=False)
        self.dino_align_proj = nn.Linear(decoder_config.dim, 1024)

    def forward(self, quant, labels, *, dino_align_layer: int | None = None):
        x_hat, _, hidden = self.dec(
            quant,
            labels,
            attn_mask=self.spatial_pyramid_attn_mask.to(quant),
            return_hidden_layer=dino_align_layer,
            readout_length=self.output_len,
        )
        if dino_align_layer is None:
            return x_hat
        return x_hat, self.dino_align_proj(hidden[:, -self.output_len :])
