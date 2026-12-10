from __future__ import annotations

import os
from typing import Any, Optional

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import einsum, nn

from .config import AttnMode, Config
from .util import checkpoint, default, exists, zero_module


_ATTN_PRECISION = os.environ.get("ATTN_PRECISION", "fp32")


def _reshape_heads(tensor: torch.Tensor, heads: int) -> torch.Tensor:
    return rearrange(tensor, "b n (h d) -> b h n d", h=heads)


def _merge_heads(tensor: torch.Tensor) -> torch.Tensor:
    return rearrange(tensor, "b h n d -> b n (h d)")


def _resolve_spatial_shape(
    spatial_prompt_state: dict[str, Any],
    query_tokens: int,
) -> tuple[int, int]:
    height, width = spatial_prompt_state["spatial_shape"]
    spatial_shape = (int(height), int(width))
    if spatial_shape[0] * spatial_shape[1] != int(query_tokens):
        raise ValueError(
            f"spatial prompt shape {spatial_shape} does not match "
            f"{query_tokens} query tokens"
        )
    return spatial_shape


def _run_spatial_aware_cross_attention(
    module,
    x: torch.Tensor,
    context: torch.Tensor,
    spatial_prompt_state: dict[str, Any],
    mask=None,
):
    del mask
    q = module.to_q(x)
    dynamic_prompts = spatial_prompt_state["dynamic_prompts"]
    num_spatial_tokens = int(spatial_prompt_state["num_spatial_tokens"])
    num_regular_tokens = int(dynamic_prompts.shape[1]) - num_spatial_tokens
    if num_regular_tokens <= 0:
        raise ValueError("spatial-aware attention requires regular prompt tokens")

    regular_prompts = dynamic_prompts[:, :num_regular_tokens]
    k_text = module.to_k(context)
    v_text = module.to_v(context)
    k_dynamic = module.to_k(dynamic_prompts)
    v_regular = module.to_v(regular_prompts)

    heads = module.heads
    q_heads = _reshape_heads(q, heads)
    k_text_heads = _reshape_heads(k_text, heads)
    v_text_heads = _reshape_heads(v_text, heads)
    k_dynamic_heads = _reshape_heads(k_dynamic, heads)
    v_regular_heads = _reshape_heads(v_regular, heads)
    attn_scale = getattr(module, "scale", None)
    if attn_scale is None:
        attn_scale = float(getattr(module, "dim_head")) ** -0.5

    with torch.autocast(
        enabled=False,
        device_type="cuda" if str(x.device).startswith("cuda") else "cpu",
    ):
        q_eval = q_heads.float() if _ATTN_PRECISION == "fp32" else q_heads
        k_text_eval = (
            k_text_heads.float() if _ATTN_PRECISION == "fp32" else k_text_heads
        )
        sim_text = torch.matmul(q_eval, k_text_eval.transpose(-1, -2)) * attn_scale

        k_dynamic_eval = (
            k_dynamic_heads.float()
            if _ATTN_PRECISION == "fp32"
            else k_dynamic_heads
        )
        sim_dynamic = torch.matmul(
            q_eval, k_dynamic_eval.transpose(-1, -2)
        ) * attn_scale
        regular_gate = spatial_prompt_state["regular_prompt_gate"].type_as(
            sim_dynamic
        ).view(sim_dynamic.shape[0], 1, 1, 1)
        spatial_gate = spatial_prompt_state["spatial_prompt_gate"].type_as(
            sim_dynamic
        ).view(sim_dynamic.shape[0], 1, 1, 1)
        sim_dynamic[..., :num_regular_tokens] = sim_dynamic[
            ..., :num_regular_tokens
        ] + torch.log(regular_gate.clamp(min=1e-6))
        sim_dynamic[..., num_regular_tokens:] = sim_dynamic[
            ..., num_regular_tokens:
        ] + torch.log(spatial_gate.clamp(min=1e-6))
        sim_full = torch.cat([sim_text, sim_dynamic], dim=-1)
        attn_full = sim_full.softmax(dim=-1)

    spatial_start = int(k_text.shape[1]) + num_regular_tokens
    attn_spatial = attn_full[..., spatial_start:]
    spatial_shape = _resolve_spatial_shape(spatial_prompt_state, q.shape[1])

    spatial_write = attn_spatial.detach().mean(dim=1)
    write_weights = spatial_write.permute(0, 2, 1)
    write_mass = write_weights.sum(dim=-1, keepdim=True)
    normalized_write = write_weights / write_mass.clamp(min=1e-8)
    inactive = write_mass <= 1e-8

    spatial_guidance = spatial_prompt_state["spatial_guidance"]
    if tuple(spatial_guidance.shape[-2:]) != spatial_shape:
        spatial_guidance = F.interpolate(
            spatial_guidance,
            size=spatial_shape,
            mode="bilinear",
            align_corners=False,
        )
    source_seq = rearrange(
        spatial_guidance,
        "b c h w -> b (h w) c",
    ).contiguous()
    source_seq = spatial_prompt_state["source_pre_norm"](source_seq)
    slot_feat = einsum("b l p, b p c -> b l c", normalized_write, source_seq)
    slot_feat = slot_feat.masked_fill(inactive.expand_as(slot_feat), 0.0)
    spatial_values = spatial_prompt_state["spatial_value_proj"](slot_feat)
    spatial_values = spatial_values.masked_fill(
        inactive.expand_as(spatial_values), 0.0
    )
    v_spatial = module.to_v(spatial_values)
    v_spatial_heads = _reshape_heads(v_spatial, heads)
    v_full = torch.cat([v_text_heads, v_regular_heads, v_spatial_heads], dim=2)

    attn_out = torch.matmul(attn_full.type_as(v_full), v_full)
    out = _merge_heads(attn_out).type_as(x)
    return module.to_out(out)



class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = (
            nn.Sequential(nn.Linear(dim, inner_dim), nn.GELU())
            if not glu
            else GEGLU(dim, inner_dim)
        )

        self.net = nn.Sequential(
            project_in, nn.Dropout(dropout), nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)


def Normalize(in_channels):
    return torch.nn.GroupNorm(
        num_groups=32, num_channels=in_channels, eps=1e-6, affine=True
    )


class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        print(
            f"Setting up {self.__class__.__name__} (vanilla). Query dim is {query_dim}, context_dim is {context_dim} and using "
            f"{heads} heads."
        )
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head**-0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None, spatial_prompt_state=None):
        h = self.heads
        attention_role = getattr(self, "_attention_role", "unknown")

        if spatial_prompt_state is not None and attention_role == "cross":
            return _run_spatial_aware_cross_attention(
                self,
                x=x,
                context=default(context, x),
                spatial_prompt_state=spatial_prompt_state,
                mask=mask,
            )

        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> (b h) n d", h=h), (q, k, v))
        
        if _ATTN_PRECISION == "fp32":
            
            with torch.autocast(
                enabled=False,
                device_type="cuda" if str(x.device).startswith("cuda") else "cpu",
            ):
                q, k = q.float(), k.float()
                sim = einsum("b i d, b j d -> b i j", q, k) * self.scale
        else:
            sim = einsum("b i d, b j d -> b i j", q, k) * self.scale

        del q, k

        if exists(mask):
            mask = rearrange(mask, "b ... -> b (...)")
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, "b j -> (b h) () j", h=h)
            sim.masked_fill_(~mask, max_neg_value)

        
        sim = sim.softmax(dim=-1)
        out = einsum("b i j, b j d -> b i d", sim, v)
        out = rearrange(out, "(b h) n d -> b n (h d)", h=h)
        return self.to_out(out)


class MemoryEfficientCrossAttention(nn.Module):
    
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        print(
            f"Setting up {self.__class__.__name__} (xformers). Query dim is {query_dim}, context_dim is {context_dim} and using "
            f"{heads} heads."
        )
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.heads = heads
        self.dim_head = dim_head

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )
        self.attention_op: Optional[Any] = None

    def forward(self, x, context=None, mask=None, spatial_prompt_state=None):
        if (
            spatial_prompt_state is not None
            and getattr(self, "_attention_role", "unknown") == "cross"
        ):
            return _run_spatial_aware_cross_attention(
                self,
                x=x,
                context=default(context, x),
                spatial_prompt_state=spatial_prompt_state,
                mask=mask,
            )
        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        b, _, _ = q.shape
        q, k, v = map(
            lambda t: t.unsqueeze(3)
            .reshape(b, t.shape[1], self.heads, self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b * self.heads, t.shape[1], self.dim_head)
            .contiguous(),
            (q, k, v),
        )

        
        out = Config.xformers.ops.memory_efficient_attention(
            q, k, v, attn_bias=None, op=self.attention_op
        )

        if exists(mask):
            raise NotImplementedError
        out = (
            out.unsqueeze(0)
            .reshape(b, self.heads, out.shape[1], self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b, out.shape[1], self.heads * self.dim_head)
        )
        return self.to_out(out)


class SDPCrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        print(
            f"Setting up {self.__class__.__name__} (sdp). Query dim is {query_dim}, context_dim is {context_dim} and using "
            f"{heads} heads."
        )
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.heads = heads
        self.dim_head = dim_head

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None, spatial_prompt_state=None):
        if (
            spatial_prompt_state is not None
            and getattr(self, "_attention_role", "unknown") == "cross"
        ):
            return _run_spatial_aware_cross_attention(
                self,
                x=x,
                context=default(context, x),
                spatial_prompt_state=spatial_prompt_state,
                mask=mask,
            )
        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        b, _, _ = q.shape
        q, k, v = map(
            lambda t: t.unsqueeze(3)
            .reshape(b, t.shape[1], self.heads, self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b * self.heads, t.shape[1], self.dim_head)
            .contiguous(),
            (q, k, v),
        )

        
        out = F.scaled_dot_product_attention(q, k, v)

        if exists(mask):
            raise NotImplementedError
        out = (
            out.unsqueeze(0)
            .reshape(b, self.heads, out.shape[1], self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b, out.shape[1], self.heads * self.dim_head)
        )
        return self.to_out(out)


class BasicTransformerBlock(nn.Module):
    ATTENTION_MODES = {
        AttnMode.VANILLA: CrossAttention,  
        AttnMode.XFORMERS: MemoryEfficientCrossAttention,
        AttnMode.SDP: SDPCrossAttention,
    }

    def __init__(
        self,
        dim,
        n_heads,
        d_head,
        dropout=0.0,
        context_dim=None,
        gated_ff=True,
        checkpoint=True,
        disable_self_attn=False,
    ):
        super().__init__()
        attn_cls = self.ATTENTION_MODES[Config.attn_mode]
        self.disable_self_attn = disable_self_attn
        self.attn1 = attn_cls(
            query_dim=dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
            context_dim=context_dim if self.disable_self_attn else None,
        )  
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        self.attn2 = attn_cls(
            query_dim=dim,
            context_dim=context_dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
        )  
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint
        self.attn1._attention_role = "self"
        self.attn2._attention_role = "cross"
        self._spatial_prompt_state = None
        self._spatial_prompt_state_static = None

    def forward(self, x, context=None, spatial_prompt_state=None):
        if spatial_prompt_state is None:
            self._spatial_prompt_state = None
            self._spatial_prompt_state_static = None
            return checkpoint(
                self._forward, (x, context), self.parameters(), self.checkpoint
            )
        if context is None:
            raise ValueError("spatial-aware cross-attention requires text context")
        self._spatial_prompt_state_static = {
            "num_spatial_tokens": spatial_prompt_state["num_spatial_tokens"],
            "spatial_shape": spatial_prompt_state["spatial_shape"],
            "source_pre_norm": spatial_prompt_state["source_pre_norm"],
            "spatial_value_proj": spatial_prompt_state["spatial_value_proj"],
        }
        checkpoint_inputs = (
            x,
            context,
            spatial_prompt_state["dynamic_prompts"],
            spatial_prompt_state["spatial_guidance"],
            spatial_prompt_state["regular_prompt_gate"],
            spatial_prompt_state["spatial_prompt_gate"],
        )
        checkpoint_params = tuple(
            spatial_prompt_state["source_pre_norm"].parameters()
        ) + tuple(
            spatial_prompt_state["spatial_value_proj"].parameters()
        )
        return checkpoint(
            self._forward_with_spatial_prompt_state,
            checkpoint_inputs,
            tuple(self.parameters()) + checkpoint_params,
            self.checkpoint,
        )

    def _forward(self, x, context=None):
        x = (
            self.attn1(
                self.norm1(x), context=context if self.disable_self_attn else None
            )
            + x
        )
        x = self.attn2(
            self.norm2(x),
            context=context,
            spatial_prompt_state=self._spatial_prompt_state,
        ) + x
        x = self.ff(self.norm3(x)) + x
        return x

    def _forward_with_spatial_prompt_state(
        self,
        x,
        context,
        dynamic_prompts,
        spatial_guidance,
        regular_prompt_gate,
        spatial_prompt_gate,
    ):
        if self._spatial_prompt_state_static is None:
            raise RuntimeError("spatial prompt state metadata is not initialized")
        self._spatial_prompt_state = {
            "dynamic_prompts": dynamic_prompts,
            "spatial_guidance": spatial_guidance,
            "regular_prompt_gate": regular_prompt_gate,
            "spatial_prompt_gate": spatial_prompt_gate,
            "source_pre_norm": self._spatial_prompt_state_static["source_pre_norm"],
            "spatial_value_proj": self._spatial_prompt_state_static[
                "spatial_value_proj"
            ],
            "num_spatial_tokens": self._spatial_prompt_state_static[
                "num_spatial_tokens"
            ],
            "spatial_shape": self._spatial_prompt_state_static["spatial_shape"],
        }
        return self._forward(x, context)


class SpatialTransformer(nn.Module):
    def __init__(
        self,
        in_channels,
        n_heads,
        d_head,
        depth=1,
        dropout=0.0,
        context_dim=None,
        disable_self_attn=False,
        use_linear=False,
        use_checkpoint=True,
    ):
        super().__init__()
        if exists(context_dim) and not isinstance(context_dim, list):
            context_dim = [context_dim]
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)
        if not use_linear:
            self.proj_in = nn.Conv2d(
                in_channels, inner_dim, kernel_size=1, stride=1, padding=0
            )
        else:
            self.proj_in = nn.Linear(in_channels, inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    inner_dim,
                    n_heads,
                    d_head,
                    dropout=dropout,
                    context_dim=context_dim[d],
                    disable_self_attn=disable_self_attn,
                    checkpoint=use_checkpoint,
                )
                for d in range(depth)
            ]
        )
        if not use_linear:
            self.proj_out = zero_module(
                nn.Conv2d(inner_dim, in_channels, kernel_size=1, stride=1, padding=0)
            )
        else:
            self.proj_out = zero_module(nn.Linear(in_channels, inner_dim))
        self.use_linear = use_linear

    def forward(self, x, context=None, spatial_prompt_state=None):
        
        if not isinstance(context, list):
            context = [context]
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        if not self.use_linear:
            x = self.proj_in(x)
        x = rearrange(x, "b c h w -> b (h w) c").contiguous()
        if self.use_linear:
            x = self.proj_in(x)
        block_spatial_prompt_state = None
        if spatial_prompt_state is not None:
            block_spatial_prompt_state = dict(spatial_prompt_state)
            block_spatial_prompt_state["spatial_shape"] = (int(h), int(w))
        for i, block in enumerate(self.transformer_blocks):
            block_context = context[i] if i < len(context) else context[-1]
            x = block(
                x,
                context=block_context,
                spatial_prompt_state=block_spatial_prompt_state,
            )
        if self.use_linear:
            x = self.proj_out(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w).contiguous()
        if not self.use_linear:
            x = self.proj_out(x)
        return x + x_in
