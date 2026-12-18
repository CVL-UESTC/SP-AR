"""VGG16 LPIPS from https://github.com/richzhang/PerceptualSimilarity."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

LPIPS_DIR = Path(__file__).resolve().parents[1] / "resources" / "lpips"


class LPIPS(nn.Module):
    def __init__(self):
        super().__init__()
        self.scaling_layer = ScalingLayer()
        self.net = vgg16()
        self.lin0 = NetLinLayer(64)
        self.lin1 = NetLinLayer(128)
        self.lin2 = NetLinLayer(256)
        self.lin3 = NetLinLayer(512)
        self.lin4 = NetLinLayer(512)
        head = torch.load(LPIPS_DIR / "vgg.pth", map_location="cpu", weights_only=True)
        self.load_state_dict(head, strict=False)
        self.requires_grad_(False)

    def forward(self, input, target):
        in0_input, in1_input = (self.scaling_layer(input), self.scaling_layer(target))
        outs0, outs1 = self.net(in0_input), self.net(in1_input)
        lins = [self.lin0, self.lin1, self.lin2, self.lin3, self.lin4]
        layer_losses = []
        for out0, out1, lin in zip(outs0, outs1, lins):
            diff = (normalize_tensor(out0) - normalize_tensor(out1)).square()
            layer_losses.append(lin.model(diff).mean(dim=(2, 3), keepdim=True))
        return torch.stack(layer_losses).sum(dim=0)


class ScalingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "shift", torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None]
        )
        self.register_buffer(
            "scale", torch.tensor([0.458, 0.448, 0.450])[None, :, None, None]
        )

    def forward(self, inp):
        return (inp - self.shift) / self.scale


class NetLinLayer(nn.Module):
    """A learned 1x1 projection used by LPIPS."""

    def __init__(self, chn_in):
        super().__init__()
        # The released LPIPS head stores the convolution at lin*.model.1.weight.
        self.model = nn.Sequential(nn.Dropout(), nn.Conv2d(chn_in, 1, 1, bias=False))


class vgg16(torch.nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.vgg16(weights=None, init_weights=False)
        backbone.load_state_dict(torch.load(
            LPIPS_DIR / "vgg16-397923af.pth", map_location="cpu", weights_only=True
        ))
        features = backbone.features
        self.slice1 = features[:4]
        self.slice2 = features[4:9]
        self.slice3 = features[9:16]
        self.slice4 = features[16:23]
        self.slice5 = features[23:30]

    def forward(self, x):
        relu1_2 = self.slice1(x)
        relu2_2 = self.slice2(relu1_2)
        relu3_3 = self.slice3(relu2_2)
        relu4_3 = self.slice4(relu3_3)
        relu5_3 = self.slice5(relu4_3)
        return relu1_2, relu2_2, relu3_3, relu4_3, relu5_3


def normalize_tensor(x, eps=1e-10):
    return x / (x.square().sum(dim=1, keepdim=True).sqrt() + eps)
