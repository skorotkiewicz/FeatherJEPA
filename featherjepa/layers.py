"""Core neural layers for FeatherJEPA."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import FeatherJEPAConfig


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class FactorizedPLE(nn.Module):
    """PLE-style per-layer token embeddings with factorized storage.

    A literal [layers, vocab, width] table is too large for a reference model.
    This keeps the same semantics while using token and layer factors.
    """

    def __init__(self, vocab_size: int, num_layers: int, width: int, ple_dim: int) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab_size, ple_dim)
        self.layer = nn.Embedding(num_layers, ple_dim)
        self.proj = nn.Linear(ple_dim, width, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.02))

    def forward(self, token_ids: Tensor, layer_idx: int) -> Tensor:
        layer_ids = torch.full_like(token_ids, layer_idx)
        ple = self.token(token_ids.clamp_min(0)) + self.layer(layer_ids)
        return self.proj(ple) * self.scale


class NestedSwiGLU(nn.Module):
    """Matryoshka FFN: execute a prefix of the hidden width at runtime."""

    def __init__(self, width: int, multiplier: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(width * multiplier)
        self.hidden = hidden
        self.gate_proj = nn.Linear(width, hidden)
        self.up_proj = nn.Linear(width, hidden)
        self.down_proj = nn.Linear(hidden, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, active_fraction: float = 1.0) -> Tensor:
        active = max(1, min(self.hidden, round(self.hidden * active_fraction)))
        gate_w = self.gate_proj.weight[:active]
        gate_b = None if self.gate_proj.bias is None else self.gate_proj.bias[:active]
        up_w = self.up_proj.weight[:active]
        up_b = None if self.up_proj.bias is None else self.up_proj.bias[:active]
        down_w = self.down_proj.weight[:, :active]

        gate = F.linear(x, gate_w, gate_b)
        up = F.linear(x, up_w, up_b)
        hidden = F.silu(gate) * up
        hidden = self.dropout(hidden)
        return F.linear(hidden, down_w, self.down_proj.bias)


class MemoryMixer(nn.Module):
    """Cheap recurrent/SSM-like mixer with fixed-size state."""

    def __init__(self, width: int, kernel_size: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        self.width = width
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(width, width * 2)
        self.depthwise = nn.Conv1d(width, width, kernel_size=kernel_size, groups=width)
        self.decay_logit = nn.Parameter(torch.zeros(width))
        self.out_proj = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        batch, seq_len, width = x.shape
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        padded = F.pad(value.transpose(1, 2), (self.kernel_size - 1, 0))
        value = self.depthwise(padded).transpose(1, 2)

        if state is None:
            state = torch.zeros(batch, width, dtype=x.dtype, device=x.device)

        decay = torch.sigmoid(self.decay_logit).view(1, width)
        outputs: list[Tensor] = []
        for index in range(seq_len):
            state = decay * state + (1.0 - decay) * value[:, index]
            outputs.append(state)

        y = torch.stack(outputs, dim=1)
        y = torch.sigmoid(gate) * y
        return self.out_proj(self.dropout(y)), state


class GroupedQueryAttention(nn.Module):
    """Small MQA/GQA attention used by local and global layers."""

    def __init__(
        self,
        width: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if width % num_heads != 0:
            raise ValueError("width must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.width = width
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = width // num_heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(width, num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        source: Tensor,
        attn_mask: Tensor | None = None,
        source_mask: Tensor | None = None,
    ) -> Tensor:
        batch, query_len, _ = x.shape
        source_len = source.shape[1]
        q = self.q_proj(x).view(batch, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(source).view(batch, source_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(source).view(batch, source_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.num_kv_heads != self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask.bool(), torch.finfo(scores.dtype).min)
        if source_mask is not None:
            scores = scores.masked_fill(~source_mask[:, None, None, :].bool(), torch.finfo(scores.dtype).min)

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        y = torch.matmul(weights, v).transpose(1, 2).contiguous().view(batch, query_len, self.width)
        return self.out_proj(y)


class LocalAttention(nn.Module):
    def __init__(self, config: FeatherJEPAConfig, causal: bool = True) -> None:
        super().__init__()
        self.window = config.local_window
        self.causal = causal
        self.attn = GroupedQueryAttention(
            config.latent_width,
            config.num_heads,
            config.num_kv_heads,
            config.dropout,
        )

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device)
        delta = positions[:, None] - positions[None, :]
        if self.causal:
            allowed = (delta >= 0) & (delta < self.window)
        else:
            allowed = delta.abs() < self.window
        return self.attn(x, x, allowed[None, None, :, :], attention_mask)


class GlobalAnchorAttention(nn.Module):
    """Sparse global layer that attends through anchor tokens."""

    def __init__(self, config: FeatherJEPAConfig, causal: bool = True) -> None:
        super().__init__()
        self.anchor_stride = config.anchor_stride
        self.causal = causal
        self.attn = GroupedQueryAttention(
            config.latent_width,
            config.num_heads,
            config.num_kv_heads,
            config.dropout,
        )

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        seq_len = x.shape[1]
        anchor_positions = torch.arange(0, seq_len, max(1, self.anchor_stride), device=x.device)
        if anchor_positions[-1] != seq_len - 1:
            anchor_positions = torch.cat([anchor_positions, anchor_positions.new_tensor([seq_len - 1])])
        source = x.index_select(1, anchor_positions)

        if self.causal:
            query_positions = torch.arange(seq_len, device=x.device)
            allowed = anchor_positions[None, :] <= query_positions[:, None]
        else:
            allowed = torch.ones(seq_len, anchor_positions.numel(), device=x.device, dtype=torch.bool)

        source_mask = None
        if attention_mask is not None:
            source_mask = attention_mask.index_select(1, anchor_positions)
        return self.attn(x, source, allowed[None, None, :, :], source_mask)


@dataclass
class CoreOutput:
    hidden: Tensor
    states: list[Tensor | None]


class FeatherBlock(nn.Module):
    def __init__(self, config: FeatherJEPAConfig, layer_idx: int, kind: str, ple: FactorizedPLE | None) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.kind = kind
        self.norm1 = RMSNorm(config.latent_width)
        self.norm2 = RMSNorm(config.latent_width)
        self.ffn = NestedSwiGLU(config.latent_width, config.ffn_multiplier, config.dropout)
        self.ple = ple

        if kind == "memory":
            self.mixer: nn.Module = MemoryMixer(config.latent_width, dropout=config.dropout)
        elif kind == "local_attention":
            self.mixer = LocalAttention(config)
        elif kind == "global_attention":
            self.mixer = GlobalAnchorAttention(config)
        else:
            raise ValueError(f"unknown layer kind {kind!r}")

    def forward(
        self,
        x: Tensor,
        token_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        ffn_fraction: float = 1.0,
        state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        residual = x
        y = self.norm1(x)
        new_state = None
        if self.kind == "memory":
            y, new_state = self.mixer(y, state)  # type: ignore[misc]
        else:
            y = self.mixer(y, attention_mask)  # type: ignore[misc]
        x = residual + y
        x = x + self.ffn(self.norm2(x), active_fraction=ffn_fraction)
        if self.ple is not None and token_ids is not None:
            x = x + self.ple(token_ids, self.layer_idx)
        return x, new_state


class ElasticHybridCore(nn.Module):
    """Hybrid recurrent/local/global backbone with elastic depth and width."""

    def __init__(self, config: FeatherJEPAConfig) -> None:
        super().__init__()
        self.config = config
        ple = (
            FactorizedPLE(config.vocab_size, config.num_layers, config.latent_width, config.ple_dim)
            if config.enable_ple
            else None
        )
        self.blocks = nn.ModuleList(
            FeatherBlock(config, index, kind, ple) for index, kind in enumerate(config.layer_pattern)
        )
        self.final_norm = RMSNorm(config.latent_width)

    def forward(
        self,
        x: Tensor,
        token_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        active_layers: int | None = None,
        ffn_fraction: float = 1.0,
        states: list[Tensor | None] | None = None,
    ) -> CoreOutput:
        active_layers = active_layers or len(self.blocks)
        active_layers = min(active_layers, len(self.blocks))
        new_states: list[Tensor | None] = []
        for index, block in enumerate(self.blocks[:active_layers]):
            state = None if states is None or index >= len(states) else states[index]
            x, new_state = block(x, token_ids, attention_mask, ffn_fraction, state)
            new_states.append(new_state)
        return CoreOutput(hidden=self.final_norm(x), states=new_states)
