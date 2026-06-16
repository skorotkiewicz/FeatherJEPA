"""Small personalization adapters for on-device fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    freeze_base: bool = True
    target_names: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, config: LoRAConfig) -> None:
        super().__init__()
        self.base = base
        self.rank = config.rank
        self.scale = config.alpha / max(1, config.rank)
        self.dropout = nn.Dropout(config.dropout)
        self.lora_a = nn.Linear(base.in_features, config.rank, bias=False)
        self.lora_b = nn.Linear(config.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)
        if config.freeze_base:
            for parameter in self.base.parameters():
                parameter.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scale


def inject_lora(module: nn.Module, config: LoRAConfig | None = None, prefix: str = "") -> nn.Module:
    """Replace targeted Linear modules with LoRA-wrapped versions."""

    config = config or LoRAConfig()
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and any(target in full_name for target in config.target_names):
            setattr(module, name, LoRALinear(child, config))
        else:
            inject_lora(child, config, full_name)
    return module


def mark_only_lora_trainable(module: nn.Module) -> None:
    for name, parameter in module.named_parameters():
        parameter.requires_grad_("lora_" in name)


def lora_parameters(module: nn.Module) -> Iterable[nn.Parameter]:
    for name, parameter in module.named_parameters():
        if "lora_" in name:
            yield parameter


def merge_lora(module: nn.Module) -> nn.Module:
    """Merge LoRA weights into base Linear layers for simple export."""

    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            delta = child.lora_b.weight @ child.lora_a.weight
            child.base.weight.data.add_(delta * child.scale)
            setattr(module, name, child.base)
        else:
            merge_lora(child)
    return module
