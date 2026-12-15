# fast-foundation-stereo

A pip/uv-installable wrapper around [NVlabs/Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo).
Upstream is research code without packaging metadata. This repo vendors it as a git submodule (pinned commit, files
unmodified) at `src/fast_foundation_stereo/upstream` and adds a `pyproject.toml` and a small inference API.

## Install

```bash
uv add "fast-foundation-stereo @ git+https://github.com/<owner>/pipable-fast-foundationstereo"
```

uv fetches the submodule. torch is not pinned (`torch>=2.6`): use your project's torch index. timm pulls in
torchvision, which otherwise comes from PyPI. To take it from the same index as torch, add it as a direct dependency
(`uv add torchvision`; uv sources only apply to direct dependencies) and route both:

```toml
[tool.uv.sources]
torch = { index = "pytorch-cu130" }
torchvision = { index = "pytorch-cu130" }
```

## Use

```python
from fast_foundation_stereo import StereoModel

model = StereoModel.from_pretrained()  # default: nvidia/c-fast-foundationstereo from Hugging Face
# or a local checkpoint: StereoModel.from_pretrained("weights/23-36-37"), a dir with the .pth (and cfg.yaml)

# left, right: rectified RGB, (B, 3, H, W) or (3, H, W), uint8 or float in [0, 255], torch or numpy
disp = model.disparity(left, right)  # (B, H, W) px, left image frame
depth = model.depth(left, right, fx=K[0, 0], baseline=0.063, scale=0.5)  # (B, H, W) metres, inf = no estimate
```

- `scale` resizes the network input (upstream recommends widths below ~1000 px); outputs are always at input
  resolution.
- `max_disp` (default 192) bounds the cost volume: the nearest measurable depth is `fx * scale * baseline / max_disp`.
  Raise it, or lower `scale`, for very close objects.
- `valid_iters` (default 8) trades refinement quality for speed; `hierarchical=True` runs upstream's coarse-to-fine
  mode.
- The first forward pass is slow (`torch.compile` / Triton compilation).

## Upstream quirks handled here

- Upstream imports itself as top-level `core` and `Utils`, and the checkpoints are pickled whole models that refer to
  those names. Importing this package therefore adds the upstream folder to `sys.path`; a different top-level `core`
  module in your environment would clash (this is checked and raises).
- The released Hugging Face checkpoint lacks the `normalize` config key that the current upstream code reads; it is set
  to upstream's default (`True`).

## Update upstream

```bash
git -C src/fast_foundation_stereo/upstream fetch && git -C src/fast_foundation_stereo/upstream checkout <commit>
git add src/fast_foundation_stereo/upstream && uv run pytest
```

## License

The upstream code is under the NVIDIA non-commercial research license
(`src/fast_foundation_stereo/upstream/LICENSE.txt`), and the Google Drive research checkpoints are research-only. The
default Hugging Face checkpoint (C-Fast-FoundationStereo) is under the NVIDIA Open Model Agreement.
