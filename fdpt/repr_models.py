"""Frozen differentiable Inception feature extractor for FDPT."""

from pathlib import Path

from torch import nn
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torch_fidelity.interpolate_compat_tensorflow import interpolate_bilinear_2d_like_tensorflow1x


class DifferentiableInception(nn.Module):
    """torch-fidelity Inception with differentiable float [0, 1] input."""

    feat_dim = 2048

    def __init__(self, weights_path: str | Path):
        super().__init__()
        path = Path(weights_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing FDPT Inception weights: {path}. "
                'Place the Inception weights in resources/fid/. See "Data and resources" in README.md.'
            )

        inception = FeatureExtractorInceptionV3(
            "inception-v3-compat", ["2048"], feature_extractor_weights_path=str(path)
        )
        self.features = nn.Sequential(
            inception.Conv2d_1a_3x3, inception.Conv2d_2a_3x3, inception.Conv2d_2b_3x3, inception.MaxPool_1,
            inception.Conv2d_3b_1x1, inception.Conv2d_4a_3x3, inception.MaxPool_2,
            inception.Mixed_5b, inception.Mixed_5c, inception.Mixed_5d,
            inception.Mixed_6a, inception.Mixed_6b, inception.Mixed_6c, inception.Mixed_6d, inception.Mixed_6e,
            inception.Mixed_7a, inception.Mixed_7b, inception.Mixed_7c, inception.AvgPool,
        )
        self.eval().requires_grad_(False)

    def forward(self, images):
        x = interpolate_bilinear_2d_like_tensorflow1x(
            images.float() * 255.0, size=(299, 299), align_corners=False
        )
        x = (x - 128.0) / 128.0
        return self.features(x).flatten(1).float()
