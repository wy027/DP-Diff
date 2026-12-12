# DP-Diff

DP-Diff restores nighttime hazy images using Stable Diffusion 2.1, IRControlNet, and a Dynamic Prompt and Spatial Guidance (DPSG) module. DPSG generates stage-specific prompts for the U-Net from the input image and diffusion timestep.

The [DPSG implementation](dp_diff/model/dpsg.py) is in the `dp_diff` Python package.

## Setup

Run the commands below from the DP-Diff directory in a Python environment with a CUDA-capable GPU.

```bash
python -m pip install -r requirements.txt
```

## Inference

Download the [model weights from Baidu Netdisk](https://pan.baidu.com/s/1PfMmib-9zQn4W4qKJoXZJg?pwd=p9bb) using extraction code `p9bb`.

Place the Stable Diffusion 2.1 512-base checkpoint at `weights/v2-1_512-ema-pruned.ckpt` and the trained DP-Diff checkpoint at `weights/dp_diff.pt`. Put input PNG or JPEG images in `inputs/`, then run

```bash
python inference.py
```

Restored images are written to `outputs/` at their original resolution. The defaults are 50 sampling steps, seed 42, and the prompt `a clear daytime image`. Edit [the inference configuration](configs/inference.yaml) to change paths or defaults. Use `--overwrite` to regenerate existing outputs.

## Training on RINH

Download the [RINH dataset from Baidu Netdisk](https://pan.baidu.com/s/1e52CE6H23EDLQoXfStJ1Aw?pwd=kp68) using extraction code `kp68`. Place the `train/` and `test/` folders under `datasets/RINH/`.

RINH pairs each nighttime hazy image with a clean target of the same filename and dimensions. The training split contains 676 pairs and the test split contains 50 pairs. Both splits use the same directory layout.

```text
datasets/RINH/train/
├── hazy/
│   ├── architecture_0.png
│   └── architecture_1.png
└── gt/
    ├── architecture_0.png
    └── architecture_1.png
```

With the Stable Diffusion checkpoint in place, start training with

```bash
python train.py --config configs/train.yaml
```

The [training configuration](configs/train.yaml) uses 512 × 512 crops, a batch size of 5, and a noise-prediction MSE loss. IRControlNet warms up for 5,000 steps at a learning rate of 3e-5. Joint training then uses 2e-5 for the original ControlNet parameter group and 6e-5 for the prompt parameter group. The run is configured for up to 25,000 steps and saves a checkpoint every 5,000 steps under `experiments/dp_diff/checkpoints/`. To evaluate the 20,000-step checkpoint from your run, set `inference.model_path` to `experiments/dp_diff/checkpoints/0020000.pt`.
