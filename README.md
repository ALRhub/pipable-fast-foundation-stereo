# fast-foundation-stereo

A pip/uv-installable wrapper around [NVlabs/Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo).
Upstream is research code without packaging metadata. This repo vendors it as a git submodule (pinned commit, files
unmodified) at `src/fast_foundation_stereo/upstream` and adds a `pyproject.toml` and a small inference API.

## Use

```python
from fast_foundation_stereo import StereoModel

model = StereoModel.from_pretrained()  # default: nvidia/c-fast-foundationstereo from Hugging Face
# or a local checkpoint: StereoModel.from_pretrained("weights/23-36-37"), a dir with the .pth (and cfg.yaml)

# left, right: rectified RGB, (B, 3, H, W) or (3, H, W), uint8 or float in [0, 255], torch or numpy
disp = model.disparity(left, right)  # (B, H, W) px, left image frame
depth = model.depth(left, right, fx=K[0, 0], baseline=0.063, scale=0.5)  # (B, H, W) metres, inf = no estimate
```


## Upstream quirks handled here

- Upstream imports itself as top-level `core` and `Utils`, and the checkpoints are pickled whole models that refer to
  those names. Importing this package therefore adds the upstream folder to `sys.path`; a different top-level `core`
  module in your environment would clash (this is checked and raises).
- The released Hugging Face checkpoint lacks the `normalize` config key that the current upstream code reads; it is set
  to upstream's default (`True`).
