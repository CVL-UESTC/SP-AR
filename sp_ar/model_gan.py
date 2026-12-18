import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class NLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator as in Pix2Pix.

    Reference:
        https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py
    """

    def __init__(self, input_nc=3, ndf=64, n_layers=3):
        super().__init__()
        kw = 4
        padw = 1
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True),
        ]
        nf_mult = 1
        for n in range(1, n_layers + 1):
            previous = nf_mult
            nf_mult = min(2**n, 8)
            stride = 1 if n == n_layers else 2
            sequence += [
                nn.Conv2d(
                    ndf * previous, ndf * nf_mult, kernel_size=kw,
                    stride=stride, padding=padw, bias=False,
                ),
                nn.BatchNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]

        sequence.append(nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, padding=padw))
        self.main = nn.Sequential(*sequence)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        with torch.no_grad():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, 0.0, 0.02)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.normal_(module.weight, 1.0, 0.02)
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


class FrozenDINOv2LargePatch14(nn.Module):
    """
    Frozen DINOv2 ViT-L/14 feature extractor backed by timm. Input images are
    expected in [-1, 1], and forward returns patch features shaped [B, C, H, W].
    """

    def __init__(
        self,
        model_name="vit_large_patch14_dinov2.lvd142m",
        pretrained_root="resources/timm",
        img_size=224,
        patch_size=14,
    ):
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "FrozenDINOv2LargePatch14 requires timm. Install timm before "
                "enabling DINOv2 decoder alignment."
            ) from exc

        if img_size is not None and img_size % patch_size != 0:
            raise ValueError(
                "img_size must be divisible by patch_size, "
                f"got {img_size} and {patch_size}"
            )

        self.img_size = img_size

        self.model = timm.create_model(
            model_name,
            pretrained=False,
            dynamic_img_size=True,
            num_classes=0,
        )
        ckpt_path = os.path.join(
            os.path.expanduser(str(pretrained_root)),
            model_name,
            "model.safetensors",
        )
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"DINOv2 checkpoint not found: {ckpt_path}")
        from safetensors.torch import load_file as load_safetensors_file

        self.model.load_state_dict(load_safetensors_file(ckpt_path), strict=True)

        # x \in [-1, 1] -> ImageNet normalized input expected by DINOv2/timm.
        m = torch.tensor((0.485, 0.456, 0.406))
        s = torch.tensor((0.229, 0.224, 0.225))
        self.register_buffer("x_scale", (0.5 / s).reshape(1, 3, 1, 1))
        self.register_buffer("x_shift", ((0.5 - m) / s).reshape(1, 3, 1, 1))

        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        with torch.amp.autocast("cuda", enabled=False):
            x = (self.x_scale * x.float()).add_(self.x_shift)
            if self.img_size is not None and x.shape[-2:] != (self.img_size, self.img_size):
                x = F.interpolate(
                    x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False
                )

        tokens = self.model.forward_features(x)
        patches = tokens[:, self.model.num_prefix_tokens:]
        batch, count, channels = patches.shape
        grid = math.isqrt(count)
        if grid * grid != count:
            raise ValueError(f"Patch token count is not square: {count}")
        return patches.transpose(1, 2).reshape(batch, channels, grid, grid).contiguous()


def vanilla_d_loss(
    logits_real: torch.Tensor, logits_fake: torch.Tensor
) -> torch.Tensor:
    loss_real = torch.mean(F.softplus(-logits_real))
    loss_fake = torch.mean(F.softplus(logits_fake))
    d_loss = loss_real + loss_fake
    return d_loss


def vanilla_gen_loss(logit_fake: torch.Tensor) -> torch.Tensor:
    return torch.mean(F.softplus(-logit_fake))


class LeCAM_EMA(nn.Module):
    def __init__(self, init: float = 0.0, decay: float = 0.999):
        super().__init__()
        self.register_buffer("logits_real_ema", torch.tensor(init))
        self.register_buffer("logits_fake_ema", torch.tensor(init))
        self.decay = decay

    @torch.no_grad()
    def update(self, logits_real: torch.Tensor, logits_fake: torch.Tensor):
        self.logits_real_ema.lerp_(logits_real.mean().detach().float(), 1 - self.decay)
        self.logits_fake_ema.lerp_(logits_fake.mean().detach().float(), 1 - self.decay)


@torch.compiler.disable
def _compute_r1_loss(discriminator, x, r1_weight):
    real_images = x.clone().detach().requires_grad_(True)
    d_r1_logits = discriminator(real_images)
    sum_r1_logits = d_r1_logits.sum()
    r1_grads = torch.autograd.grad(
        outputs=[sum_r1_logits],
        inputs=[real_images],
        create_graph=True,
        only_inputs=True,
    )[0]
    r1_penalty = r1_grads.pow(2).sum(axis=[1, 2, 3])
    r1_loss = (r1_penalty * r1_weight / 2).mean()
    return r1_loss


def lecam_reg(real_pred: torch.Tensor, fake_pred: torch.Tensor, lecam_ema: LeCAM_EMA):
    a = F.relu(real_pred - lecam_ema.logits_fake_ema)
    b = F.relu(lecam_ema.logits_real_ema - fake_pred)
    reg = a.pow(2).mean() + b.pow(2).mean()
    return reg


class GANLoss(nn.Module):
    def __init__(
        self,
        disc_dim: int = 64,
        disc_num_layers: int = 3,
        disc_in_channels: int = 3,
        lecam_loss_weight: float = 0.001,
        r1_weight: float = 0.01,
    ):
        super().__init__()
        self.discriminator = NLayerDiscriminator(
            input_nc=disc_in_channels, n_layers=disc_num_layers, ndf=disc_dim,
        )

        # LeCAM regularization
        self.lecam_loss_weight = lecam_loss_weight
        self.lecam_ema = LeCAM_EMA()
        self.r1_weight = r1_weight

    def forward(self, x, x_hat, global_step, loss="G", *, log_metrics=True):
        # generator update
        if loss == "G":
            # discriminator loss (for generator)
            logits_fake = self.discriminator(x_hat.contiguous())
            generator_adv_loss = vanilla_gen_loss(logits_fake)

            metrics = {"GAN/gen_G_loss_vanilla": generator_adv_loss.detach()} if log_metrics else {}
            return generator_adv_loss, metrics

        # discriminator update
        if loss == "D":
            logits_fake = self.discriminator(x_hat.contiguous().detach())
            logits_real = self.discriminator(x.contiguous().detach())

            disc_loss = vanilla_d_loss(logits_real, logits_fake)
            self.lecam_ema.update(logits_real, logits_fake)
            lecam_loss = self.lecam_loss_weight * lecam_reg(logits_real, logits_fake, self.lecam_ema)
            d_adversarial_loss = disc_loss + lecam_loss

            r1_loss = None
            if (global_step + 1) % 25 == 0:
                r1_loss = _compute_r1_loss(
                    self.discriminator, x, self.r1_weight
                )
                d_adversarial_loss = d_adversarial_loss + r1_loss

            if not log_metrics:
                return d_adversarial_loss, {}
            metrics = {
                "GAN/disc_loss": disc_loss.detach(),
                "GAN/lecam_loss": lecam_loss.detach(),
                "GAN/prob_real": logits_real.detach().sigmoid().mean(),
                "GAN/prob_fake": logits_fake.detach().sigmoid().mean(),
            }
            if r1_loss is not None:
                metrics["GAN/r1_loss"] = r1_loss.detach()
            return d_adversarial_loss, metrics
        raise ValueError(f"Unknown GAN loss mode: {loss!r}")
