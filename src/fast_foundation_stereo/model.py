"""Load a Fast-FoundationStereo checkpoint and run it on rectified stereo pairs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

UPSTREAM_DIR = Path(__file__).resolve().parent / "upstream"
DEFAULT_REPO_ID = "nvidia/c-fast-foundationstereo"
CHECKPOINT_NAME = "model_best_bp2_serialize.pth"


def _import_upstream():
    """Make the upstream code importable under the names its pickled checkpoints use (`core.*`, `Utils`).

    Upstream imports itself by those top-level names (and appends its root to sys.path on import anyway), and
    `core.foundation_stereo` aliases the `foundation_stereo_ori.*` modules the checkpoints also reference."""
    if not (UPSTREAM_DIR / "core").is_dir():
        raise ImportError(f"Fast-FoundationStereo sources not found at {UPSTREAM_DIR}: was the git submodule fetched?")
    loaded = sys.modules.get("core")
    if loaded is not None and Path(getattr(loaded, "__file__", "") or "").resolve().parent != UPSTREAM_DIR / "core":
        raise ImportError(
            f"a different top-level module 'core' is already imported ({loaded!r}); it shadows the "
            "Fast-FoundationStereo sources, which must be importable as 'core'"
        )
    if str(UPSTREAM_DIR) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_DIR))
    fs = importlib.import_module("core.foundation_stereo")
    padder = importlib.import_module("core.utils.utils").InputPadder
    return fs, padder


def _resolve_checkpoint(checkpoint: str | Path, revision: str | None) -> Path:
    path = Path(checkpoint).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        candidates = [path / CHECKPOINT_NAME] if (path / CHECKPOINT_NAME).is_file() else sorted(path.glob("*.pth"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"expected exactly one .pth checkpoint in {path}, found {len(candidates)}")
        return candidates[0]
    if path.is_absolute() or str(checkpoint).startswith((".", "~")):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    from huggingface_hub import hf_hub_download  # a Hugging Face repo id, e.g. nvidia/c-fast-foundationstereo

    return Path(hf_hub_download(str(checkpoint), CHECKPOINT_NAME, revision=revision))


def _as_batch(x: torch.Tensor | np.ndarray, device: torch.device) -> torch.Tensor:
    """(B, 3, H, W) or (3, H, W), RGB, uint8 or float in [0, 255] -> (B, 3, H, W) float32 on device."""
    x = torch.as_tensor(x)
    if x.ndim == 3:
        x = x[None]
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"expected an RGB image of shape (B, 3, H, W) or (3, H, W), got {tuple(x.shape)}")
    return x.to(device=device, dtype=torch.float32, non_blocking=True)


class StereoModel:
    """Fast-FoundationStereo: disparity (and metric depth) for rectified stereo pairs, in the left image's frame.

    Images are RGB, channels first, uint8 or float in [0, 255]. Upstream recommends image widths below ~1000 px;
    use `scale` to downsample larger images (outputs are returned at the input resolution)."""

    def __init__(
        self, model: torch.nn.Module, *, valid_iters: int = 8, max_disp: int = 192, hierarchical: bool = False
    ):
        self.model = model.eval()
        self.valid_iters = valid_iters
        self.max_disp = max_disp
        self.hierarchical = hierarchical
        _, self._padder = _import_upstream()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path = DEFAULT_REPO_ID,
        *,
        device: str | torch.device = "cuda",
        revision: str | None = None,
        **kwargs,
    ) -> StereoModel:
        """Load a checkpoint: a `.pth` file, a directory holding one (e.g. a Google Drive research checkpoint such
        as `weights/23-36-37`), or a Hugging Face repo id (default: the commercially licensed C-Fast-FoundationStereo,
        under the NVIDIA Open Model Agreement). kwargs go to __init__ (valid_iters, max_disp, hierarchical)."""
        _import_upstream()
        model = torch.load(_resolve_checkpoint(checkpoint, revision), map_location="cpu", weights_only=False)
        if "normalize" not in model.args:  # newer upstream code reads it; older checkpoints predate it (default True)
            model.args.normalize = True
        return cls(model.to(device), **kwargs)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def max_disp(self) -> int:
        """Largest disparity (px, at the network's input resolution) the cost volume covers: the nearest measurable
        depth is fx * baseline / max_disp. Larger is slower and uses more memory."""
        return self.model.args.max_disp

    @max_disp.setter
    def max_disp(self, value: int) -> None:
        self.model.args.max_disp = int(value)

    @property
    def valid_iters(self) -> int:
        return self.model.args.valid_iters

    @valid_iters.setter
    def valid_iters(self, value: int) -> None:
        self.model.args.valid_iters = int(value)

    @torch.inference_mode()
    def disparity(
        self, left: torch.Tensor | np.ndarray, right: torch.Tensor | np.ndarray, scale: float = 1.0
    ) -> torch.Tensor:
        """Left-to-right disparity in pixels of the input resolution, (B, H, W) float32 on the model's device."""
        left, right = _as_batch(left, self.device), _as_batch(right, self.device)
        if left.shape != right.shape:
            raise ValueError(f"left and right images differ in shape: {tuple(left.shape)} vs {tuple(right.shape)}")
        h, w = left.shape[-2:]
        if scale != 1.0:
            size = (round(h * scale), round(w * scale))
            left = F.interpolate(left, size=size, mode="bilinear", align_corners=False, antialias=scale < 1)
            right = F.interpolate(right, size=size, mode="bilinear", align_corners=False, antialias=scale < 1)
        if self.hierarchical:
            disp = self.model.run_hierachical(left, right, iters=self.valid_iters, test_mode=True, small_ratio=0.5)
        else:
            padder = self._padder(left.shape, divis_by=32, force_square=False)
            left_p, right_p = padder.pad(left, right)
            disp = padder.unpad(
                self.model.forward(
                    left_p, right_p, iters=self.valid_iters, test_mode=True, optimize_build_volume="pytorch1"
                )
            )
        disp = disp.float().clamp_min(0)
        if disp.shape[-2:] != (h, w):
            disp = F.interpolate(disp, size=(h, w), mode="nearest") * (w / disp.shape[-1])
        return disp[:, 0]

    def depth(
        self,
        left: torch.Tensor | np.ndarray,
        right: torch.Tensor | np.ndarray,
        fx: float,
        baseline: float,
        scale: float = 1.0,
        remove_invisible: bool = True,
    ) -> torch.Tensor:
        """Metric z-depth (units of `baseline`) in the left camera, (B, H, W) float32; inf where there is no estimate.

        fx is the focal length in pixels at the input resolution. remove_invisible marks pixels whose match would
        fall outside the right image (x - disparity < 0) as inf."""
        return disparity_to_depth(self.disparity(left, right, scale=scale), fx, baseline, remove_invisible)


def disparity_to_depth(disp: torch.Tensor, fx: float, baseline: float, remove_invisible: bool = True) -> torch.Tensor:
    """(..., H, W) disparity in px -> z-depth = fx * baseline / disparity; inf where disparity <= 0."""
    depth = fx * baseline / disp
    invalid = disp <= 0
    if remove_invisible:
        xs = torch.arange(disp.shape[-1], device=disp.device, dtype=disp.dtype)
        invalid |= xs - disp < 0
    return depth.masked_fill(invalid, float("inf"))
