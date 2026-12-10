# DP-Diff

DP-Diff restores nighttime hazy images using Stable Diffusion 2.1, IRControlNet, and a Dynamic Prompt and Spatial Guidance (DPSG) module. DPSG generates stage-specific prompts for the U-Net from the input image and diffusion timestep.

The [DPSG implementation](dp_diff/model/dpsg.py) is in the `dp_diff` Python package.

## Setup

Run the commands below from the DP-Diff directory in a Python environment with a CUDA-capable GPU.

```bash
python -m pip install -r requirements.txt
```

## Inference

Place the Stable Diffusion 2.1 512-base checkpoint at `weights/v2-1_512-ema-pruned.ckpt` and the trained DP-Diff checkpoint at `weights/dp_diff.pt`. Put input PNG or JPEG images in `inputs/`, then run

```bash
python inference.py
```

Restored images are written to `outputs/` at their original resolution. The defaults are 50 sampling steps, seed 42, and the prompt `a clear daytime image`. Edit [the inference configuration](configs/inference.yaml) to change paths or defaults. Use `--overwrite` to regenerate existing outputs.

## Training on RINH

Place paired nighttime hazy images and clean daytime targets in the following directories. Matching filenames take priority. Indexed hazy variants can also share a clean JPEG target.

```text
datasets/RINH/train/
├── hazy/
│   ├── scene001_01.png
│   └── scene001_02.png
└── gt/
    └── scene001.jpg
```

With the Stable Diffusion checkpoint in place, start training with

```bash
python train.py --config configs/train.yaml
```

The [training configuration](configs/train.yaml) uses 512 × 512 crops, a batch size of 5, and a noise-prediction MSE loss. IRControlNet warms up for 5,000 steps at a learning rate of 3e-5. Joint training then uses 2e-5 for the original ControlNet parameter group and 6e-5 for the prompt parameter group. The run is configured for up to 25,000 steps and saves a checkpoint every 5,000 steps under `experiments/dp_diff/checkpoints/`. To evaluate the 20,000-step checkpoint from your run, set `inference.model_path` to `experiments/dp_diff/checkpoints/0020000.pt`.
