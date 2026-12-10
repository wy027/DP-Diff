import os
import random
import sys
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_image_failure(
    image_path: Path,
    original_size: tuple[int, int] | None,
    resized_size: tuple[int, int] | None,
    padded_size: tuple[int, int] | None,
    error: Exception,
) -> None:
    details = [f"[inference error] image={image_path.name}", f"path={image_path}"]
    if original_size is not None:
        details.append(f"original={original_size[0]}x{original_size[1]}")
    if resized_size is not None:
        details.append(f"resized={resized_size[0]}x{resized_size[1]}")
    if padded_size is not None:
        details.append(f"padded={padded_size[0]}x{padded_size[1]}")
    details.append(f"error={type(error).__name__}: {error}")
    print(" | ".join(details), file=sys.stderr, flush=True)


def main(args) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    import torch
    from PIL import Image
    from torchvision.transforms import InterpolationMode, Resize, ToTensor
    from tqdm import tqdm

    from dp_diff.model import ControlLDM, Diffusion
    from dp_diff.pipeline import pad_to_multiples_of
    from dp_diff.sampler import SpacedSampler
    from dp_diff.utils.common import instantiate_from_config

    cfg = OmegaConf.load(args.config)
    device = torch.device(args.device)
    prompt = args.prompt if args.prompt is not None else cfg.inference.prompt
    steps = args.steps if args.steps is not None else int(cfg.inference.sample_steps)
    input_folder = Path(cfg.inference.input_folder)
    output_folder = Path(cfg.inference.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    cldm: ControlLDM = instantiate_from_config(cfg.model.cldm)
    sd = torch.load(cfg.inference.sd_path, map_location="cpu")["state_dict"]
    _, missing = cldm.load_pretrained_sd(sd)
    if missing:
        raise KeyError(
            f"pretrained Stable Diffusion checkpoint is missing {len(missing)} keys"
        )
    checkpoint = torch.load(cfg.inference.model_path, map_location="cpu")
    cldm.load_trainable_from_ckpt(checkpoint)
    cldm.eval().to(device)

    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion)
    sampler = SpacedSampler(diffusion.betas, diffusion.parameterization)
    resize_short_edge = Resize(
        512,
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    image_paths = sorted(
        path
        for path in input_folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"no input images found in {input_folder}")

    with torch.no_grad():
        for image_path in tqdm(image_paths):
            output_path = output_folder / f"{image_path.stem}.png"
            if output_path.exists() and not args.overwrite:
                continue

            original_size = None
            resized_size = None
            padded_size = None
            try:
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError("failed to read image")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image_tensor = ToTensor()(image).unsqueeze(0)
                _, _, original_height, original_width = image_tensor.shape
                original_size = (original_width, original_height)

                if original_height < 512 or original_width < 512:
                    image_tensor = resize_short_edge(image_tensor)
                _, _, resized_height, resized_width = image_tensor.shape
                resized_size = (resized_width, resized_height)

                padded_image = pad_to_multiples_of(image_tensor, multiple=64).to(device)
                _, _, padded_height, padded_width = padded_image.shape
                padded_size = (padded_width, padded_height)
                cond = cldm.prepare_condition(padded_image, [prompt])

                seed_everything(args.seed)
                x_T = torch.randn(
                    cond["c_img"].shape,
                    device=device,
                    dtype=torch.float32,
                )
                latent = sampler.sample(
                    model=cldm,
                    device=device,
                    steps=steps,
                    x_size=cond["c_img"].shape,
                    cond=cond,
                    x_T=x_T,
                    progress=False,
                )
                decoded = (cldm.vae_decode(latent) + 1) / 2
                decoded = decoded[:, :, :resized_height, :resized_width].clamp(0, 1)
                result = Resize(
                    (original_height, original_width),
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                )(decoded)[0]
                result = (
                    result.detach()
                    .permute(1, 2, 0)
                    .mul(255.0)
                    .clamp(0.0, 255.0)
                    .byte()
                    .cpu()
                    .numpy()
                )
                Image.fromarray(result).save(output_path)
            except Exception as error:
                print_image_failure(
                    image_path,
                    original_size,
                    resized_size,
                    padded_size,
                    error,
                )
                raise


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    main(parser.parse_args())
