"""Score image folders with the released Inception weights."""

import os
from pathlib import Path

import torch_fidelity

FID_RESOURCES = Path(__file__).resolve().parents[1] / "resources" / "fid"
INCEPTION_WEIGHTS = FID_RESOURCES / "weights-inception-2015-12-05-6726825d.pth"


def compute_fid(
    sample_folder: str,
    fid_statistics_file: str | None = None,
    ref_folder: str | None = None,
    *,
    inception_weights_path: str | Path = INCEPTION_WEIGHTS,
) -> tuple[float, float]:
    """Compute FID and Inception Score against images or saved statistics."""
    if not os.path.isdir(sample_folder):
        raise ValueError(f"sample folder not found: {sample_folder}")
    if ref_folder is not None:
        if not os.path.isdir(ref_folder):
            raise ValueError(f"reference folder not found: {ref_folder}")
        fid_statistics_file = None
        print(f"Computing rFID/IS against {ref_folder}")
    else:
        if fid_statistics_file is None or not os.path.isfile(fid_statistics_file):
            raise ValueError(f"FID statistics not found: {fid_statistics_file}")
        print(f"Computing gFID/IS against {fid_statistics_file}")

    metrics_dict = torch_fidelity.calculate_metrics(
        input1=sample_folder,
        input2=ref_folder,
        fid_statistics_file=fid_statistics_file,
        feature_extractor_weights_path=str(Path(inception_weights_path).expanduser()),
        cuda=True,
        isc=True,
        fid=True,
        samples_find_deep=True,
        verbose=False,
    )
    return metrics_dict["frechet_inception_distance"], metrics_dict["inception_score_mean"]
