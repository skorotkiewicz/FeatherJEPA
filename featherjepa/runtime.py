"""Device-aware elastic runtime scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import FeatherJEPAConfig


@dataclass(frozen=True)
class DeviceProfile:
    """Runtime facts used to select an elastic submodel."""

    available_ram_mb: int = 1024
    accelerator: str = "cpu"
    battery_level: float = 1.0
    thermal_state: str = "normal"
    latency_target_ms: int = 250
    task_type: str = "text"
    modalities: frozenset[str] = field(default_factory=lambda: frozenset({"text"}))


@dataclass(frozen=True)
class RuntimeSelection:
    """Concrete execution choices for one request or training batch."""

    mode: str
    active_layers: int
    depth_fraction: float
    ffn_fraction: float
    visual_token_budget: int
    audio_token_budget: int
    video_token_budget: int
    quantization: str
    use_vision: bool
    use_audio: bool
    use_video: bool
    use_sensor: bool
    enable_draft_decoding: bool


class RuntimeScheduler:
    """Select active depth, width, modality loading, and quantization mode."""

    def __init__(self, config: FeatherJEPAConfig) -> None:
        self.config = config

    def select(self, profile: DeviceProfile | None = None, mode: str | None = None) -> RuntimeSelection:
        profile = profile or DeviceProfile()
        selected_mode = mode or self._infer_mode(profile)
        depth_fraction, ffn_fraction, quantization = self._mode_shape(selected_mode)

        if profile.thermal_state.lower() in {"hot", "critical"}:
            depth_fraction = min(depth_fraction, 0.50)
            ffn_fraction = min(ffn_fraction, 0.50)
        if profile.battery_level < 0.20:
            depth_fraction = min(depth_fraction, 0.50)
            ffn_fraction = min(ffn_fraction, 0.50)

        active_layers = self.config.active_layer_count(depth_fraction)
        use_vision = "vision" in profile.modalities or "image" in profile.modalities
        use_audio = "audio" in profile.modalities or "speech" in profile.modalities
        use_video = "video" in profile.modalities
        use_sensor = "sensor" in profile.modalities or "device" in profile.modalities

        token_scale = min(1.0, max(0.25, ffn_fraction))
        return RuntimeSelection(
            mode=selected_mode,
            active_layers=active_layers,
            depth_fraction=depth_fraction,
            ffn_fraction=ffn_fraction,
            visual_token_budget=max(1, round(self.config.default_visual_tokens * token_scale)),
            audio_token_budget=max(1, round(self.config.default_audio_tokens * token_scale)),
            video_token_budget=max(1, round(self.config.default_video_tokens * token_scale)),
            quantization=quantization,
            use_vision=use_vision,
            use_audio=use_audio,
            use_video=use_video,
            use_sensor=use_sensor,
            enable_draft_decoding=selected_mode not in {"whisper", "battery_saver"},
        )

    def _infer_mode(self, profile: DeviceProfile) -> str:
        ram = profile.available_ram_mb
        accelerator = profile.accelerator.lower()
        if ram < 384 or profile.latency_target_ms < 80:
            return "whisper"
        if ram < 1024 or profile.battery_level < 0.25:
            return "nano"
        if ram < 2560:
            return "micro"
        if ram < 6144 or accelerator in {"npu", "gpu", "metal", "cuda"}:
            return "edge"
        return "pro"

    @staticmethod
    def _mode_shape(mode: str) -> tuple[float, float, str]:
        table = {
            "whisper": (0.35, 0.25, "int8"),
            "battery_saver": (0.45, 0.25, "int8"),
            "nano": (0.60, 0.50, "int8"),
            "micro": (0.75, 0.50, "int8"),
            "edge": (0.90, 0.75, "int4_weight_int8_act"),
            "pro": (1.00, 1.00, "mixed_int4_bf16"),
        }
        return table.get(mode, table["micro"])
