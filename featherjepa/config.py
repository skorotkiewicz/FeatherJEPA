"""Configuration presets for the FeatherJEPA reference model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


LayerKind = str


@dataclass(frozen=True)
class LossWeights:
    """Training objective weights from the architecture plan."""

    jepa: float = 0.45
    distill: float = 0.25
    lm: float = 0.20
    tool: float = 0.05
    safety: float = 0.05


@dataclass(frozen=True)
class FeatherJEPAConfig:
    """Model, training, and runtime shape configuration.

    The `toy` preset is intentionally tiny for smoke tests. The larger presets
    mirror the PLAN.md targets but still leave exact parameter budgets to the
    user and hardware.
    """

    name: str = "toy"
    vocab_size: int = 512
    latent_width: int = 64
    num_layers: int = 6
    num_heads: int = 4
    num_kv_heads: int = 1
    max_seq_len: int = 512
    local_window: int = 64
    anchor_stride: int = 64
    ffn_multiplier: float = 4.0
    nested_ffn_fractions: tuple[float, ...] = (0.25, 0.50, 0.75, 1.0)
    dropout: float = 0.0
    ple_dim: int = 32
    enable_ple: bool = True

    text_vocab_floor: int = 260
    modality_count: int = 6
    default_visual_tokens: int = 32
    default_audio_tokens: int = 32
    default_video_tokens: int = 32
    sensor_dim: int = 16

    jepa_mask_ratio: float = 0.35
    jepa_predictor_layers: int = 2
    jepa_predictor_multiplier: float = 2.0
    ema_decay: float = 0.996
    variance_target: float = 1.0
    covariance_weight: float = 0.04
    temporal_weight: float = 0.05
    cross_modal_weight: float = 0.05

    draft_tokens: int = 4
    retrieval_dim: int = 128
    num_tool_classes: int = 16
    num_safety_classes: int = 4
    num_value_heads: int = 1

    loss_weights: LossWeights = field(default_factory=LossWeights)

    def asdict(self) -> dict[str, Any]:
        data = asdict(self)
        data["loss_weights"] = asdict(self.loss_weights)
        return data

    @property
    def head_dim(self) -> int:
        if self.latent_width % self.num_heads != 0:
            raise ValueError("latent_width must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        return self.latent_width // self.num_heads

    @property
    def layer_pattern(self) -> tuple[LayerKind, ...]:
        base: tuple[LayerKind, ...] = (
            "memory",
            "memory",
            "local_attention",
            "memory",
            "memory",
            "global_attention",
        )
        pattern = [base[i % len(base)] for i in range(self.num_layers)]
        return tuple(pattern)

    def active_layer_count(self, depth_fraction: float) -> int:
        depth_fraction = min(1.0, max(0.05, depth_fraction))
        return max(1, round(self.num_layers * depth_fraction))


_PRESETS: dict[str, FeatherJEPAConfig] = {
    "toy": FeatherJEPAConfig(
        name="toy",
        vocab_size=512,
        latent_width=64,
        num_layers=6,
        num_heads=4,
        num_kv_heads=1,
        max_seq_len=512,
        local_window=32,
        anchor_stride=32,
        ple_dim=16,
        default_visual_tokens=8,
        default_audio_tokens=8,
        default_video_tokens=8,
        retrieval_dim=64,
    ),
    "nano": FeatherJEPAConfig(
        name="nano",
        vocab_size=64_000,
        latent_width=384,
        num_layers=18,
        num_heads=6,
        num_kv_heads=1,
        max_seq_len=8_192,
        local_window=256,
        anchor_stride=256,
        ple_dim=64,
        default_visual_tokens=32,
        default_audio_tokens=32,
        default_video_tokens=32,
        retrieval_dim=128,
    ),
    "micro": FeatherJEPAConfig(
        name="micro",
        vocab_size=128_000,
        latent_width=512,
        num_layers=30,
        num_heads=8,
        num_kv_heads=2,
        max_seq_len=8_192,
        local_window=512,
        anchor_stride=512,
        ple_dim=96,
        default_visual_tokens=64,
        default_audio_tokens=64,
        default_video_tokens=64,
        retrieval_dim=256,
    ),
    "edge": FeatherJEPAConfig(
        name="edge",
        vocab_size=160_000,
        latent_width=768,
        num_layers=36,
        num_heads=12,
        num_kv_heads=3,
        max_seq_len=16_384,
        local_window=1_024,
        anchor_stride=1_024,
        ple_dim=128,
        default_visual_tokens=128,
        default_audio_tokens=96,
        default_video_tokens=96,
        retrieval_dim=384,
    ),
    "pro": FeatherJEPAConfig(
        name="pro",
        vocab_size=256_000,
        latent_width=1_280,
        num_layers=48,
        num_heads=16,
        num_kv_heads=4,
        max_seq_len=32_768,
        local_window=2_048,
        anchor_stride=2_048,
        ple_dim=192,
        default_visual_tokens=256,
        default_audio_tokens=128,
        default_video_tokens=128,
        retrieval_dim=512,
    ),
}


def get_config(name: str = "toy", **overrides: Any) -> FeatherJEPAConfig:
    """Return a named config preset with optional dataclass-field overrides."""

    key = name.lower()
    if key not in _PRESETS:
        options = ", ".join(sorted(_PRESETS))
        raise KeyError(f"unknown FeatherJEPA preset {name!r}; choose one of: {options}")
    base = _PRESETS[key]
    values = base.asdict()
    loss_values = values.pop("loss_weights")
    if "loss_weights" in overrides and isinstance(overrides["loss_weights"], dict):
        loss_values.update(overrides.pop("loss_weights"))
    values.update(overrides)
    return FeatherJEPAConfig(**values, loss_weights=LossWeights(**loss_values))


def list_presets() -> tuple[str, ...]:
    return tuple(sorted(_PRESETS))
