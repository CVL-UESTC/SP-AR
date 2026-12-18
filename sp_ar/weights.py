"""Load frozen SP-AR components from explicit weight files."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from sp_ar.decoder import Decoder
from sp_ar.encoder import VectorQuantizer
from sp_ar.model_ar import ARModel


def load_quantizer(config, enc_path: Path, device: torch.device):
    quantizer = VectorQuantizer(**config["Quantizer"]).eval().requires_grad_(False)
    with safe_open(str(enc_path), framework="pt", device="cpu") as weights:
        quantizer.load_state_dict({
            key.removeprefix("quantizer."): weights.get_tensor(key)
            for key in weights.keys() if key.startswith("quantizer.")
        })
    return quantizer.to(device)


def load_decoder(config, path: Path, device: torch.device):
    decoder = Decoder(config).eval().requires_grad_(False)
    decoder.load_state_dict(load_file(str(path)))
    return decoder.to(device)


def load_ar_model(config, path: Path, device: torch.device):
    if path.suffix != ".safetensors" or not path.is_file():
        raise ValueError(f"Expected an AR .safetensors file, got: {path}")
    model = ARModel(config).eval().requires_grad_(False)
    model.load_state_dict(load_file(str(path)))
    return model.to(device)
