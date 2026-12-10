from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .util import conv_nd, linear, timestep_embedding


STAGE_NAMES = ("input", "middle", "output")
GROUP_SLICES = {
    "shallow": (0, 6),
    "bridge": (6, 9),
    "deep": (9, 13),
}


class DynamicPromptGenerationModule(nn.Module):
    def __init__(
        self,
        prompt_hidden_dim: int,
        context_dim: int,
        timestep_channels: int,
        num_dynamic_tokens: int,
        num_spatial_tokens: int,
        max_timesteps: int,
    ) -> None:
        super().__init__()
        if not 0 < num_spatial_tokens < num_dynamic_tokens:
            raise ValueError(
                "num_spatial_tokens must be positive and smaller than "
                "num_dynamic_tokens"
            )

        self.prompt_hidden_dim = prompt_hidden_dim
        self.context_dim = context_dim
        self.timestep_channels = timestep_channels
        self.num_dynamic_tokens = int(num_dynamic_tokens)
        self.num_spatial_tokens = int(num_spatial_tokens)
        self.num_regular_tokens = self.num_dynamic_tokens - self.num_spatial_tokens
        self.max_timesteps = max(1, int(max_timesteps))
        self.stage_names = STAGE_NAMES

        self.time_mlp = nn.Sequential(
            linear(timestep_channels, prompt_hidden_dim),
            nn.SiLU(),
            linear(prompt_hidden_dim, prompt_hidden_dim),
        )
        self.stage_embeddings = nn.Parameter(torch.randn(3, prompt_hidden_dim) * 0.02)

        self.enc_shallow = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.enc_bridge = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.enc_time = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.mid_bridge = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.mid_deep = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.mid_time = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.dec_shallow = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.dec_bridge = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.dec_deep = linear(prompt_hidden_dim, prompt_hidden_dim)
        self.dec_time = linear(prompt_hidden_dim, prompt_hidden_dim)

        self.norm_enc = nn.LayerNorm(prompt_hidden_dim)
        self.norm_mid = nn.LayerNorm(prompt_hidden_dim)
        self.norm_dec = nn.LayerNorm(prompt_hidden_dim)

        self.regular_head_enc = linear(
            prompt_hidden_dim, self.num_regular_tokens * context_dim
        )
        self.regular_head_mid = linear(
            prompt_hidden_dim, self.num_regular_tokens * context_dim
        )
        self.regular_head_dec = linear(
            prompt_hidden_dim, self.num_regular_tokens * context_dim
        )
        self.regular_slot_biases = nn.Parameter(
            torch.randn(3, self.num_regular_tokens, context_dim) * 0.02
        )

        self.spatial_head_enc = linear(
            prompt_hidden_dim, self.num_spatial_tokens * context_dim
        )
        self.spatial_head_mid = linear(
            prompt_hidden_dim, self.num_spatial_tokens * context_dim
        )
        self.spatial_head_dec = linear(
            prompt_hidden_dim, self.num_spatial_tokens * context_dim
        )
        self.spatial_slot_biases = nn.Parameter(
            torch.randn(3, self.num_spatial_tokens, context_dim) * 0.02
        )

        self.gate_amplitude = 0.25
        self.regular_gate_bias = nn.Parameter(
            torch.tensor([0.447633, 0.165616, -0.105816], dtype=torch.float32)
        )
        self.regular_gate_scale = nn.Parameter(
            torch.tensor([-0.612405, -0.414144, -0.564720], dtype=torch.float32)
        )
        self.spatial_gate_bias = nn.Parameter(
            torch.tensor([-0.211560, 0.000253, 0.347007], dtype=torch.float32)
        )
        self.spatial_gate_scale = nn.Parameter(
            torch.tensor([0.529032, 0.506325, 0.865568], dtype=torch.float32)
        )

    def _build_tokens(
        self,
        head: nn.Module,
        hidden: torch.Tensor,
        count: int,
    ) -> torch.Tensor:
        return head(hidden).view(hidden.shape[0], count, self.context_dim)

    def _compute_stage_gates(
        self,
        timesteps: torch.Tensor,
        reference: torch.Tensor,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        timestep_denom = float(max(1, self.max_timesteps - 1))
        late_ratio = 1.0 - timesteps.float() / timestep_denom
        time_phase = late_ratio.clamp(0.0, 1.0).type_as(reference) - 0.5
        gates = {}
        for stage_idx, stage_name in enumerate(self.stage_names):
            regular_gate = 1.0 + self.gate_amplitude * torch.tanh(
                self.regular_gate_bias[stage_idx].type_as(reference)
                + self.regular_gate_scale[stage_idx].type_as(reference) * time_phase
            )
            spatial_gate = 1.0 + self.gate_amplitude * torch.tanh(
                self.spatial_gate_bias[stage_idx].type_as(reference)
                + self.spatial_gate_scale[stage_idx].type_as(reference) * time_phase
            )
            gates[stage_name] = {
                "regular": regular_gate.unsqueeze(-1).unsqueeze(-1),
                "spatial": spatial_gate.unsqueeze(-1).unsqueeze(-1),
            }
        return gates

    def forward(
        self,
        group_features: Dict[str, torch.Tensor],
        timesteps: torch.Tensor,
        reference: torch.Tensor,
    ) -> tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        time_cond = self.time_mlp(
            timestep_embedding(timesteps, self.timestep_channels, repeat_only=False)
        ).type_as(reference)
        shallow = group_features["shallow"].type_as(reference)
        bridge = group_features["bridge"].type_as(reference)
        deep = group_features["deep"].type_as(reference)

        hidden = {
            "input": self.norm_enc(
                self.enc_shallow(shallow)
                + self.enc_bridge(bridge)
                + self.enc_time(time_cond)
                + self.stage_embeddings[0].type_as(reference)
            ),
            "middle": self.norm_mid(
                self.mid_bridge(bridge)
                + self.mid_deep(deep)
                + self.mid_time(time_cond)
                + self.stage_embeddings[1].type_as(reference)
            ),
            "output": self.norm_dec(
                self.dec_shallow(shallow)
                + self.dec_bridge(bridge)
                + self.dec_deep(deep)
                + self.dec_time(time_cond)
                + self.stage_embeddings[2].type_as(reference)
            ),
        }
        regular_heads = {
            "input": self.regular_head_enc,
            "middle": self.regular_head_mid,
            "output": self.regular_head_dec,
        }
        spatial_heads = {
            "input": self.spatial_head_enc,
            "middle": self.spatial_head_mid,
            "output": self.spatial_head_dec,
        }

        dynamic_prompts = {}
        for stage_idx, stage_name in enumerate(self.stage_names):
            regular_tokens = self._build_tokens(
                regular_heads[stage_name],
                hidden[stage_name],
                self.num_regular_tokens,
            )
            regular_tokens = regular_tokens + self.regular_slot_biases[
                stage_idx
            ].type_as(reference).unsqueeze(0)
            spatial_tokens = self._build_tokens(
                spatial_heads[stage_name],
                hidden[stage_name],
                self.num_spatial_tokens,
            )
            spatial_tokens = spatial_tokens + self.spatial_slot_biases[
                stage_idx
            ].type_as(reference).unsqueeze(0)
            dynamic_prompts[stage_name] = torch.cat(
                [regular_tokens, spatial_tokens],
                dim=1,
            ).type_as(reference)

        return dynamic_prompts, self._compute_stage_gates(timesteps, reference)


class SpatialGuidanceFeatureModule(nn.Module):
    

    def __init__(self, prompt_hidden_dim: int, context_dim: int) -> None:
        super().__init__()
        self.stage_names = STAGE_NAMES
        self.stage_specs = {
            "input": {
                "sources": ("shallow", "bridge"),
                "target": "shallow",
                "init_logits": (2.0, 0.0),
            },
            "middle": {
                "sources": ("bridge", "deep"),
                "target": "bridge",
                "init_logits": (2.0, 0.0),
            },
            "output": {
                "sources": ("shallow", "bridge", "deep"),
                "target": "shallow",
                "init_logits": (0.0, 2.0, -0.5),
            },
        }
        self.stage_source_logits = nn.ParameterDict(
            {
                stage: nn.Parameter(
                    torch.tensor(spec["init_logits"], dtype=torch.float32)
                )
                for stage, spec in self.stage_specs.items()
            }
        )
        self.source_pre_norm = nn.ModuleList(
            [nn.LayerNorm(prompt_hidden_dim) for _ in self.stage_names]
        )
        self.spatial_value_proj = nn.ModuleList(
            [linear(prompt_hidden_dim, context_dim) for _ in self.stage_names]
        )

    @staticmethod
    def _resize(
        feature: torch.Tensor,
        target_size: tuple[int, int],
    ) -> torch.Tensor:
        if feature.shape[2:] == target_size:
            return feature
        return F.interpolate(
            feature,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

    def forward(
        self,
        spatial_features: Dict[str, torch.Tensor],
        reference: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        stage_features = {}
        for stage_name, stage_spec in self.stage_specs.items():
            target_size = spatial_features[stage_spec["target"]].shape[2:]
            weights = self.stage_source_logits[stage_name].type_as(reference).softmax(
                dim=0
            )
            mixed = None
            for weight, source_name in zip(weights, stage_spec["sources"]):
                source = self._resize(
                    spatial_features[source_name].type_as(reference),
                    target_size,
                )
                mixed = weight * source if mixed is None else mixed + weight * source
            stage_features[stage_name] = mixed
        return stage_features


class DPSG(nn.Module):
    

    def __init__(
        self,
        control_feature_channels: Sequence[int],
        prompt_hidden_dim: int,
        context_dim: int,
        timestep_channels: int,
        num_dynamic_tokens: int,
        num_spatial_tokens: int,
        max_timesteps: int = 1000,
    ) -> None:
        super().__init__()
        if len(control_feature_channels) != 13:
            raise ValueError(
                "DPSG expects 13 IRControlNet features, got "
                f"{len(control_feature_channels)}"
            )
        self.stage_names = STAGE_NAMES
        self.num_dynamic_tokens = int(num_dynamic_tokens)
        self.num_spatial_tokens = int(num_spatial_tokens)

        self.feature_projections = nn.ModuleList(
            [
                conv_nd(2, channels, prompt_hidden_dim, 1, padding=0)
                for channels in control_feature_channels
            ]
        )
        self.group_logits = nn.ParameterDict(
            {
                name: nn.Parameter(torch.zeros(end - start))
                for name, (start, end) in GROUP_SLICES.items()
            }
        )
        self.dpgm = DynamicPromptGenerationModule(
            prompt_hidden_dim=prompt_hidden_dim,
            context_dim=context_dim,
            timestep_channels=timestep_channels,
            num_dynamic_tokens=num_dynamic_tokens,
            num_spatial_tokens=num_spatial_tokens,
            max_timesteps=max_timesteps,
        )
        self.sgfm = SpatialGuidanceFeatureModule(
            prompt_hidden_dim=prompt_hidden_dim,
            context_dim=context_dim,
        )

    @staticmethod
    def _resize(
        feature: torch.Tensor,
        target_size: tuple[int, int],
    ) -> torch.Tensor:
        if feature.shape[2:] == target_size:
            return feature
        return F.interpolate(
            feature,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

    def _aggregate_group(
        self,
        projected_features: Sequence[torch.Tensor],
        group_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start, end = GROUP_SLICES[group_name]
        features = projected_features[start:end]
        target_h = max(int(feature.shape[2]) for feature in features)
        target_w = max(int(feature.shape[3]) for feature in features)
        weights = self.group_logits[group_name].softmax(dim=0).type_as(features[0])
        pooled = sum(
            weight * feature.mean(dim=(2, 3))
            for weight, feature in zip(weights, features)
        )
        spatial = sum(
            weight * self._resize(feature, (target_h, target_w))
            for weight, feature in zip(weights, features)
        )
        return pooled, spatial

    def _aggregate_control_features(
        self,
        control_features: Sequence[torch.Tensor],
    ) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        if len(control_features) != 13:
            raise ValueError(
                f"DPSG expects 13 IRControlNet features, got {len(control_features)}"
            )
        projected = [
            projection(feature)
            for projection, feature in zip(self.feature_projections, control_features)
        ]
        pooled_groups = {}
        spatial_groups = {}
        for group_name in GROUP_SLICES:
            pooled, spatial = self._aggregate_group(projected, group_name)
            pooled_groups[group_name] = pooled
            spatial_groups[group_name] = spatial
        return pooled_groups, spatial_groups

    def forward(
        self,
        control_features: Sequence[torch.Tensor],
        timesteps: torch.Tensor,
        reference: torch.Tensor,
    ) -> Dict[str, Dict[str, object]]:
        pooled_groups, spatial_groups = self._aggregate_control_features(
            control_features
        )
        dynamic_prompts, gates = self.dpgm(
            pooled_groups,
            timesteps,
            reference,
        )
        spatial_guidance = self.sgfm(spatial_groups, reference)

        prompt_state = {}
        for stage_idx, stage_name in enumerate(self.stage_names):
            prompt_state[stage_name] = {
                "dynamic_prompts": dynamic_prompts[stage_name],
                "num_spatial_tokens": self.num_spatial_tokens,
                "spatial_guidance": spatial_guidance[stage_name],
                "regular_prompt_gate": gates[stage_name]["regular"],
                "spatial_prompt_gate": gates[stage_name]["spatial"],
                "source_pre_norm": self.sgfm.source_pre_norm[stage_idx],
                "spatial_value_proj": self.sgfm.spatial_value_proj[stage_idx],
            }
        return prompt_state
