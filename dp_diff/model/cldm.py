from typing import Dict, List, Set, Tuple

import torch
from torch import nn

from .clip import FrozenOpenCLIPEmbedder
from .controlnet import ControlNet, ControlledUnetModel
from .dpsg import DPSG
from .util import GroupNorm32
from .vae import AutoencoderKL


def disabled_train(self: nn.Module) -> nn.Module:
    return self


class ControlLDM(nn.Module):
    def __init__(
        self,
        unet_cfg,
        vae_cfg,
        clip_cfg,
        controlnet_cfg,
        dpsg_cfg,
        latent_scale_factor,
    ):
        super().__init__()
        context_dim = unet_cfg["context_dim"]
        prompt_hidden_dim = dpsg_cfg.get("prompt_hidden_dim", context_dim)

        self.unet = ControlledUnetModel(**unet_cfg)
        self.vae = AutoencoderKL(**vae_cfg)
        self.clip = FrozenOpenCLIPEmbedder(**clip_cfg)
        self.controlnet = ControlNet(**controlnet_cfg)
        self.dpsg = DPSG(
            control_feature_channels=self.controlnet.control_feature_channels,
            prompt_hidden_dim=prompt_hidden_dim,
            context_dim=context_dim,
            timestep_channels=controlnet_cfg["model_channels"],
            num_dynamic_tokens=dpsg_cfg["num_dynamic_tokens"],
            num_spatial_tokens=dpsg_cfg["num_spatial_tokens"],
            max_timesteps=dpsg_cfg.get("max_timesteps", 1000),
        )
        self.dpsg_enabled = True
        self.scale_factor = latent_scale_factor
        self.control_scales = [1.0] * 13

    @torch.no_grad()
    def load_pretrained_sd(
        self, sd: Dict[str, torch.Tensor]
    ) -> Tuple[Set[str], Set[str]]:
        module_map = {
            "unet": "model.diffusion_model",
            "vae": "first_stage_model",
            "clip": "cond_stage_model",
        }
        modules = [("unet", self.unet), ("vae", self.vae), ("clip", self.clip)]
        used = set()
        missing = set()
        for name, module in modules:
            init_sd = {}
            for key in module.state_dict():
                target_key = ".".join([module_map[name], key])
                if target_key not in sd:
                    missing.add(target_key)
                    continue
                init_sd[key] = sd[target_key].clone()
                used.add(target_key)
            module.load_state_dict(init_sd, strict=False)

        for module in (self.vae, self.clip, self.unet):
            module.eval()
            module.train = disabled_train
            module.requires_grad_(False)
        return set(sd) - used, missing

    @torch.no_grad()
    def load_trainable_from_ckpt(self, sd: Dict[str, Dict[str, torch.Tensor]]) -> None:
        required = {"controlnet", "dpsg"}
        if set(sd) != required:
            raise KeyError(
                "DP-Diff checkpoint must contain exactly "
                f"{sorted(required)}, got {sorted(sd)}"
            )
        self.controlnet.load_state_dict(sd["controlnet"], strict=True)
        self.dpsg.load_state_dict(sd["dpsg"], strict=True)

    @torch.no_grad()
    def load_controlnet_from_unet(self) -> Tuple[Set[str], Set[str]]:
        unet_sd = self.unet.state_dict()
        scratch_sd = self.controlnet.state_dict()
        init_sd = {}
        init_with_new_zero = set()
        init_with_scratch = set()
        for key, value in scratch_sd.items():
            if key not in unet_sd:
                init_sd[key] = value.clone()
                init_with_scratch.add(key)
                continue
            target = unet_sd[key]
            if value.size() == target.size():
                init_sd[key] = target.clone()
                continue
            d_ic = value.size(1) - target.size(1)
            oc, _, height, width = value.size()
            zeros = torch.zeros((oc, d_ic, height, width), dtype=target.dtype)
            init_sd[key] = torch.cat((target, zeros), dim=1)
            init_with_new_zero.add(key)
        self.controlnet.load_state_dict(init_sd, strict=True)
        return init_with_new_zero, init_with_scratch

    def vae_encode(self, image: torch.Tensor, sample: bool = True) -> torch.Tensor:
        posterior = self.vae.encode(image)
        z = posterior.sample() if sample else posterior.mode()
        return z * self.scale_factor

    def vae_decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z / self.scale_factor)

    def prepare_condition(
        self, cond_img: torch.Tensor, txt: List[str]
    ) -> Dict[str, torch.Tensor]:
        return {
            "c_txt": self.clip.encode(txt),
            "c_img": self.vae_encode(cond_img * 2 - 1, sample=False),
        }

    def forward(self, x_noisy, t, cond):
        required_condition = {"c_txt", "c_img"}
        if set(cond) != required_condition:
            raise KeyError(
                "condition must contain exactly "
                f"{sorted(required_condition)}, got {sorted(cond)}"
            )
        c_txt = cond["c_txt"]
        c_img = cond["c_img"]
        control_features = self.controlnet(
            x=x_noisy,
            hint=c_img,
            timesteps=t,
            context=c_txt,
        )

        if self.dpsg_enabled:
            spatial_prompt_state = self.dpsg(
                control_features=control_features,
                timesteps=t,
                reference=c_txt,
            )
        else:
            spatial_prompt_state = None
        control = [
            value * scale
            for value, scale in zip(control_features, self.control_scales)
        ]

        return self.unet(
            x=x_noisy,
            timesteps=t,
            context=c_txt,
            spatial_prompt_state=spatial_prompt_state,
            control=list(control),
            only_mid_control=False,
        )

    def trainable_state_dict(self) -> Dict[str, Dict[str, torch.Tensor]]:
        return {
            "controlnet": self.controlnet.state_dict(),
            "dpsg": self.dpsg.state_dict(),
        }

    def set_dpsg_enabled(self, enabled: bool) -> None:
        self.dpsg_enabled = bool(enabled)
        self.dpsg.requires_grad_(self.dpsg_enabled)

    def cast_dtype(self, dtype: torch.dtype) -> "ControlLDM":
        self.unet.dtype = dtype
        self.controlnet.dtype = dtype
        self.dpsg.type(dtype)
        for module in (
            self.unet.input_blocks,
            self.unet.middle_block,
            self.unet.output_blocks,
            self.controlnet.input_blocks,
            self.controlnet.zero_convs,
            self.controlnet.middle_block,
            self.controlnet.middle_block_out,
        ):
            module.type(dtype)

        def cast_groupnorm_32(module):
            if isinstance(module, GroupNorm32):
                module.type(torch.float32)

        for module in (
            self.unet.input_blocks,
            self.unet.middle_block,
            self.unet.output_blocks,
            self.controlnet.input_blocks,
            self.controlnet.zero_convs,
            self.controlnet.middle_block,
            self.controlnet.middle_block_out,
        ):
            module.apply(cast_groupnorm_32)
        return self
