import os
from argparse import ArgumentParser
from itertools import chain
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dp_diff.model import ControlLDM, Diffusion
from dp_diff.utils.common import instantiate_from_config


def checkpoint_step(path: str) -> int:
    stem = Path(path).stem
    if not stem.isdigit():
        raise ValueError(
            "resume checkpoint filename must be the numeric training step, "
            f"for example 0005000.pt; got {Path(path).name}"
        )
    return int(stem)


def main(args) -> None:
    accelerator = Accelerator(split_batches=True)
    set_seed(args.seed, device_specific=True)
    device = accelerator.device
    cfg = OmegaConf.load(args.config)

    exp_dir = Path(cfg.train.exp_dir)
    checkpoint_dir = exp_dir / "checkpoints"
    if accelerator.is_main_process:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    cldm: ControlLDM = instantiate_from_config(cfg.model.cldm)
    sd = torch.load(cfg.train.sd_path, map_location="cpu")["state_dict"]
    unused, missing = cldm.load_pretrained_sd(sd)
    if missing:
        raise KeyError(
            f"pretrained Stable Diffusion checkpoint is missing {len(missing)} keys"
        )
    if accelerator.is_main_process:
        print(
            f"Loaded Stable Diffusion weights from {cfg.train.sd_path} "
            f"({len(unused)} unused keys)."
        )

    resume_path = cfg.train.get("resume")
    global_step = 0
    if resume_path:
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        cldm.load_trainable_from_ckpt(torch.load(resume_path, map_location="cpu"))
        global_step = checkpoint_step(resume_path)
        if accelerator.is_main_process:
            print(f"Resuming model weights from step {global_step}.")
    else:
        cldm.load_controlnet_from_unet()

    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion)
    controlnet_warmup_lr = float(cfg.train.learning_rate)
    controlnet_lr = float(cfg.train.controlnet_learning_rate)
    prompt_lr = float(cfg.train.prompt_learning_rate)
    optimizer = torch.optim.AdamW(
        [
            {
                # These feature projections and group weights belonged to ControlNet in stage2.
                "params": chain(
                    cldm.controlnet.parameters(),
                    cldm.dpsg.feature_projections.parameters(),
                    cldm.dpsg.group_logits.parameters(),
                ),
                "lr": controlnet_warmup_lr,
            },
            {
                "params": chain(cldm.dpsg.dpgm.parameters(), cldm.dpsg.sgfm.parameters()),
                "lr": prompt_lr,
            },
        ]
    )

    dataset = instantiate_from_config(cfg.dataset.train)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.train.batch_size),
        num_workers=int(cfg.train.num_workers),
        shuffle=True,
        drop_last=True,
        pin_memory=True,
    )
    if accelerator.is_main_process:
        print(f"Training pairs: {len(dataset):,}")

    cldm.train().to(device)
    diffusion.to(device)
    cldm, optimizer, loader = accelerator.prepare(cldm, optimizer, loader)
    pure_cldm: ControlLDM = accelerator.unwrap_model(cldm)

    writer = SummaryWriter(exp_dir) if accelerator.is_main_process else None
    max_steps = int(cfg.train.train_steps)
    warmup_steps = int(cfg.train.dpsg_warmup_steps)
    log_every = int(cfg.train.log_every)
    checkpoint_every = int(cfg.train.ckpt_every)
    last_prompt_state = None
    running_losses = []

    def sync_training_phase() -> None:
        nonlocal last_prompt_state
        prompt_enabled = global_step >= warmup_steps
        if prompt_enabled == last_prompt_state:
            return
        pure_cldm.set_dpsg_enabled(prompt_enabled)
        optimizer.param_groups[0]["lr"] = (
            controlnet_lr if prompt_enabled else controlnet_warmup_lr
        )
        optimizer.param_groups[1]["lr"] = prompt_lr
        last_prompt_state = prompt_enabled
        if accelerator.is_main_process:
            phase = "joint Full-model training" if prompt_enabled else "ControlNet warmup"
            print(f"Step {global_step}: {phase}.")

    progress = tqdm(
        total=max_steps,
        initial=global_step,
        disable=not accelerator.is_main_process,
        unit="step",
    )
    while global_step < max_steps:
        for target, input_image, prompts in loader:
            if global_step >= max_steps:
                break
            sync_training_phase()
            target = target.to(device, non_blocking=True).contiguous().float()
            input_image = input_image.to(device, non_blocking=True).contiguous().float()

            with torch.no_grad():
                z_0 = pure_cldm.vae_encode(target)
                cond = pure_cldm.prepare_condition(input_image, list(prompts))
            timesteps = torch.randint(
                0,
                diffusion.num_timesteps,
                (z_0.shape[0],),
                device=device,
            )

            loss, _ = diffusion.p_losses(cldm, z_0, timesteps, cond)
            optimizer.zero_grad(set_to_none=True)
            accelerator.backward(loss)
            optimizer.step()
            global_step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{loss.item():.5f}")
            running_losses.append(loss.detach())

            if global_step % log_every == 0:
                mean_loss = torch.stack(running_losses).mean()
                mean_loss = accelerator.gather(mean_loss[None]).mean().item()
                if writer is not None:
                    writer.add_scalar("loss/denoise", mean_loss, global_step)
                running_losses.clear()

            if global_step % checkpoint_every == 0:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    torch.save(
                        pure_cldm.trainable_state_dict(),
                        checkpoint_dir / f"{global_step:07d}.pt",
                    )

    progress.close()
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
