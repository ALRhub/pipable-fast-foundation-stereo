"""GPU smoke tests on upstream's demo pair (needs CUDA and downloads the default checkpoint from Hugging Face)."""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
import torch

from fast_foundation_stereo import StereoModel, disparity_to_depth

DEMO = Path(__file__).resolve().parents[1] / "src/fast_foundation_stereo/upstream/demo_data"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def model():
    return StereoModel.from_pretrained()


@pytest.fixture(scope="module")
def demo():
    left, right = (torch.from_numpy(iio.imread(DEMO / f"{s}.png")[..., :3]).permute(2, 0, 1) for s in ("left", "right"))
    k_line, baseline = (DEMO / "K.txt").read_text().split("\n")[:2]
    return left, right, float(k_line.split()[0]), float(baseline)


def test_depth_is_plausible(model, demo):
    left, right, fx, baseline = demo
    depth = model.depth(left, right, fx, baseline)
    assert depth.shape == (1, *left.shape[-2:]) and depth.dtype == torch.float32
    finite = depth[torch.isfinite(depth)]
    assert finite.numel() > 0.9 * depth.numel()
    assert 0.2 < finite.median().item() < 2.0  # the demo scene is a tabletop about half a metre away


def test_batch_matches_single(model, demo):
    left, right, _, _ = demo
    single = model.disparity(left, right)
    batch = model.disparity(torch.stack([left, left]), torch.stack([right, right]))
    assert batch.shape[0] == 2
    diff = (batch[1:] - single).abs()
    assert diff.median() < 0.01 and (diff > 0.5).float().mean() < 1e-4  # fp16 autocast: a few pixels may flip


def test_scale_returns_input_resolution(model, demo):
    left, right, _, _ = demo
    full = model.disparity(left, right)
    half = model.disparity(left.numpy(), right.numpy(), scale=0.5)
    assert half.shape == full.shape
    assert abs(half.median().item() - full.median().item()) < 0.05 * full.median().item()


def test_disparity_to_depth():
    disp = torch.tensor([[0.0, 2.0, 1.0, 0.5]])
    depth = disparity_to_depth(disp, fx=100.0, baseline=0.1)
    assert torch.isinf(depth[0, 0]) and torch.isinf(depth[0, 1])  # no disparity / match left of the image
    np.testing.assert_allclose(depth[0, 2:].numpy(), [10.0, 20.0])
