"""Quantization-aware training helpers.

These utilities are intentionally conservative. They provide STE fake
quantization and module swapping for experiments, while the default model stays
full precision so architecture work remains easy to debug.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class QATConfig:
    weight_bits: int = 4
    activation_bits: int = 8
    symmetric: bool = True
    skip_names: tuple[str, ...] = ("lm_head", "text.embedding")


def fake_quantize_tensor(x: Tensor, bits: int, symmetric: bool = True, eps: float = 1e-8) -> Tensor:
    """Straight-through fake quantization."""

    if bits <= 0:
        return x
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = x.detach().abs().amax().clamp_min(eps) / qmax
        quantized = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    else:
        qmin, qmax = 0, 2**bits - 1
        min_val = x.detach().amin()
        max_val = x.detach().amax()
        scale = (max_val - min_val).clamp_min(eps) / (qmax - qmin)
        zero_point = torch.round(qmin - min_val / scale).clamp(qmin, qmax)
        quantized = (torch.clamp(torch.round(x / scale + zero_point), qmin, qmax) - zero_point) * scale
    return x + (quantized - x).detach()


class FakeQuantLinear(nn.Linear):
    def __init__(self, linear: nn.Linear, config: QATConfig) -> None:
        super().__init__(linear.in_features, linear.out_features, linear.bias is not None)
        self.weight.data.copy_(linear.weight.data)
        if linear.bias is not None and self.bias is not None:
            self.bias.data.copy_(linear.bias.data)
        self.qat_config = config

    def forward(self, x: Tensor) -> Tensor:
        weight = fake_quantize_tensor(self.weight, self.qat_config.weight_bits, self.qat_config.symmetric)
        x = fake_quantize_tensor(x, self.qat_config.activation_bits, symmetric=False)
        return F.linear(x, weight, self.bias)


def replace_linear_with_fake_quant(module: nn.Module, config: QATConfig | None = None, prefix: str = "") -> nn.Module:
    """Recursively replace eligible Linear modules with FakeQuantLinear."""

    config = config or QATConfig()
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if any(full_name.endswith(skip) or skip in full_name for skip in config.skip_names):
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, FakeQuantLinear(child, config))
        else:
            replace_linear_with_fake_quant(child, config, full_name)
    return module


@torch.no_grad()
def quantize_linear_weights_in_place(module: nn.Module, bits: int = 4, symmetric: bool = True) -> None:
    """Apply fake quantization to stored Linear weights for export experiments."""

    for child in module.modules():
        if isinstance(child, nn.Linear):
            child.weight.copy_(fake_quantize_tensor(child.weight, bits, symmetric))
