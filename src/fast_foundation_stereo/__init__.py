"""pip/uv-installable wrapper around NVlabs/Fast-FoundationStereo (https://github.com/NVlabs/Fast-FoundationStereo)."""

from .model import DEFAULT_REPO_ID, StereoModel, disparity_to_depth

__all__ = ["DEFAULT_REPO_ID", "StereoModel", "disparity_to_depth"]
