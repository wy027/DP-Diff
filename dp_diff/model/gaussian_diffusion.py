from typing import Tuple

import numpy as np
import torch
from torch import nn


def make_beta_schedule(
    schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3
):
    if schedule == "linear":
        return (
            np.linspace(
                linear_start**0.5,
                linear_end**0.5,
                n_timestep,
                dtype=np.float64,
            )
            ** 2
        )
    if schedule == "cosine":
        timesteps = np.arange(n_timestep + 1, dtype=np.float64) / n_timestep + cosine_s
        alphas = timesteps / (1 + cosine_s) * np.pi / 2
        alphas = np.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        return np.clip(1 - alphas[1:] / alphas[:-1], a_min=0, a_max=0.999)
    if schedule == "sqrt_linear":
        return np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)
    if schedule == "sqrt":
        return np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64) ** 0.5
    raise ValueError(f"unknown beta schedule: {schedule}")


def extract_into_tensor(
    values: torch.Tensor,
    timesteps: torch.Tensor,
    x_shape: Tuple[int, ...],
) -> torch.Tensor:
    batch_size = timesteps.shape[0]
    out = values.gather(-1, timesteps)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


def enforce_zero_terminal_snr(betas: np.ndarray) -> np.ndarray:
    betas_tensor = torch.from_numpy(betas)
    alphas_bar_sqrt = (1 - betas_tensor).cumprod(0).sqrt()
    first = alphas_bar_sqrt[0].clone()
    last = alphas_bar_sqrt[-1].clone()
    alphas_bar_sqrt = (alphas_bar_sqrt - last) * first / (first - last)
    alphas_bar = alphas_bar_sqrt**2
    alphas = torch.cat([alphas_bar[0:1], alphas_bar[1:] / alphas_bar[:-1]])
    return (1 - alphas).numpy()


class Diffusion(nn.Module):
    def __init__(
        self,
        timesteps=1000,
        beta_schedule="linear",
        loss_type="l2",
        linear_start=1e-4,
        linear_end=2e-2,
        cosine_s=8e-3,
        parameterization="eps",
        zero_snr=False,
    ):
        super().__init__()
        if parameterization not in {"eps", "x0", "v"}:
            raise ValueError(f"unsupported parameterization: {parameterization}")

        self.num_timesteps = timesteps
        self.parameterization = parameterization
        self.loss_type = loss_type
        betas = make_beta_schedule(
            beta_schedule,
            timesteps,
            linear_start=linear_start,
            linear_end=linear_end,
            cosine_s=cosine_s,
        )
        if zero_snr:
            betas = enforce_zero_terminal_snr(betas)
        alphas_cumprod = np.cumprod(1.0 - betas, axis=0)

        self.betas = betas
        self.register("sqrt_alphas_cumprod", np.sqrt(alphas_cumprod))
        self.register(
            "sqrt_one_minus_alphas_cumprod",
            np.sqrt(1.0 - alphas_cumprod),
        )

    def register(self, name: str, value: np.ndarray) -> None:
        self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def q_sample(self, x_start, t, noise):
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract_into_tensor(
                self.sqrt_one_minus_alphas_cumprod,
                t,
                x_start.shape,
            )
            * noise
        )

    def get_v(self, x, noise, t):
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x.shape) * noise
            - extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x.shape) * x
        )

    def get_loss(self, pred, target, mean=True):
        if self.loss_type == "l1":
            loss = (target - pred).abs()
            return loss.mean() if mean else loss
        if self.loss_type == "l2":
            reduction = "mean" if mean else "none"
            return torch.nn.functional.mse_loss(pred, target, reduction=reduction)
        raise ValueError(f"unsupported loss type: {self.loss_type}")

    def p_losses(self, model, x_start, t, cond):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_output = model(x_noisy, t, cond)

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        else:
            target = self.get_v(x_start, noise, t)

        loss = self.get_loss(model_output, target, mean=True)
        return loss, {"loss_total": loss.detach(), "loss_denoise": loss.detach()}
