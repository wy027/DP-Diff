from typing import Tuple

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from ..model.gaussian_diffusion import extract_into_tensor


def space_timesteps(num_timesteps: int, num_steps: int) -> set[int]:
    if num_steps <= 0 or num_steps > num_timesteps:
        raise ValueError(
            f"num_steps must be in [1, {num_timesteps}], got {num_steps}"
        )
    if num_steps == 1:
        return {0}
    stride = (num_timesteps - 1) / (num_steps - 1)
    return {round(index * stride) for index in range(num_steps)}


class SpacedSampler(nn.Module):
    def __init__(self, betas: np.ndarray, parameterization: str):
        super().__init__()
        if parameterization not in {"eps", "v"}:
            raise ValueError(f"unsupported sampling parameterization: {parameterization}")
        self.num_timesteps = len(betas)
        self.training_alphas_cumprod = np.cumprod(1.0 - betas, axis=0)
        self.parameterization = parameterization

    def register(self, name: str, value: np.ndarray) -> None:
        self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def make_schedule(self, num_steps: int) -> None:
        used_timesteps = space_timesteps(self.num_timesteps, num_steps)
        betas = []
        last_alpha_cumprod = 1.0
        for index, alpha_cumprod in enumerate(self.training_alphas_cumprod):
            if index in used_timesteps:
                betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
        self.timesteps = np.array(sorted(used_timesteps), dtype=np.int32)

        betas = np.array(betas, dtype=np.float64)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

        self.register("sqrt_alphas_cumprod", np.sqrt(alphas_cumprod))
        self.register(
            "sqrt_one_minus_alphas_cumprod",
            np.sqrt(1.0 - alphas_cumprod),
        )
        self.register("sqrt_recip_alphas_cumprod", np.sqrt(1.0 / alphas_cumprod))
        self.register(
            "sqrt_recipm1_alphas_cumprod",
            np.sqrt(1.0 / alphas_cumprod - 1),
        )
        self.register("posterior_variance", posterior_variance)
        self.register(
            "posterior_mean_coef1",
            betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - alphas_cumprod),
        )

    def _predict_xstart(self, x_t, t, model_output):
        if self.parameterization == "eps":
            return (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
                * x_t
                - extract_into_tensor(
                    self.sqrt_recipm1_alphas_cumprod,
                    t,
                    x_t.shape,
                )
                * model_output
            )
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t
            - extract_into_tensor(
                self.sqrt_one_minus_alphas_cumprod,
                t,
                x_t.shape,
            )
            * model_output
        )

    @torch.no_grad()
    def p_sample(self, model, x, model_t, t, cond):
        model_output = model(x, model_t, cond)
        pred_x0 = self._predict_xstart(x, t, model_output)
        mean = (
            extract_into_tensor(self.posterior_mean_coef1, t, x.shape) * pred_x0
            + extract_into_tensor(self.posterior_mean_coef2, t, x.shape) * x
        )
        variance = extract_into_tensor(self.posterior_variance, t, x.shape)
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (x.ndim - 1)))
        return mean + nonzero_mask * torch.sqrt(variance) * noise

    @torch.no_grad()
    def sample(
        self,
        model,
        device: str,
        steps: int,
        x_size: Tuple[int, ...],
        cond: dict[str, torch.Tensor],
        x_T: torch.Tensor | None = None,
        progress: bool = True,
    ) -> torch.Tensor:
        self.make_schedule(steps)
        self.to(device)
        x = (
            torch.randn(x_size, device=device, dtype=torch.float32)
            if x_T is None
            else x_T
        )
        timesteps = np.flip(self.timesteps)
        total_steps = len(self.timesteps)
        batch_size = x_size[0]

        for index, step in enumerate(
            tqdm(timesteps, total=total_steps, disable=not progress)
        ):
            model_t = torch.full(
                (batch_size,), step, device=device, dtype=torch.long
            )
            t = torch.full(
                (batch_size,),
                total_steps - index - 1,
                device=device,
                dtype=torch.long,
            )
            x = self.p_sample(model, x, model_t, t, cond)
        return x
