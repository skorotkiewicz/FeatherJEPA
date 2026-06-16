"""Modality encoders and the shared latent adapter."""

from __future__ import annotations

from enum import IntEnum

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import FeatherJEPAConfig


class ModalityId(IntEnum):
    TEXT = 0
    VISION = 1
    AUDIO = 2
    VIDEO = 3
    SENSOR = 4
    STATE = 5


def adaptive_token_pool(tokens: Tensor, token_budget: int) -> Tensor:
    """Pool [batch, tokens, width] to an exact token budget."""

    token_budget = max(1, int(token_budget))
    if tokens.shape[1] == token_budget:
        return tokens
    return F.adaptive_avg_pool1d(tokens.transpose(1, 2), token_budget).transpose(1, 2)


class TextEncoder(nn.Module):
    def __init__(self, config: FeatherJEPAConfig) -> None:
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.latent_width)

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.embedding(input_ids)


class VisionEncoder(nn.Module):
    """Small MobileNet/MobileViT-style image tokenizer."""

    def __init__(self, config: FeatherJEPAConfig) -> None:
        super().__init__()
        width = config.latent_width
        mid = max(16, width // 2)
        self.stem = nn.Sequential(
            nn.Conv2d(3, mid, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(mid),
            nn.SiLU(),
            nn.Conv2d(mid, mid, kernel_size=3, stride=1, padding=1, groups=mid),
            nn.Conv2d(mid, width, kernel_size=1),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1, groups=width),
            nn.Conv2d(width, width, kernel_size=1),
            nn.SiLU(),
        )

    def forward(self, images: Tensor, token_budget: int) -> Tensor:
        if images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)
        if images.shape[1] != 3:
            raise ValueError("vision encoder expects 1 or 3 image channels")
        features = self.stem(images)
        tokens = features.flatten(2).transpose(1, 2)
        return adaptive_token_pool(tokens, token_budget)


class AudioEncoder(nn.Module):
    """Streaming audio tokenizer that emits low-rate semantic tokens."""

    def __init__(self, config: FeatherJEPAConfig) -> None:
        super().__init__()
        width = config.latent_width
        self.net = nn.Sequential(
            nn.Conv1d(1, width // 2, kernel_size=9, stride=4, padding=4),
            nn.GroupNorm(1, width // 2),
            nn.SiLU(),
            nn.Conv1d(width // 2, width, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(1, width),
            nn.SiLU(),
            nn.Conv1d(width, width, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
        )

    def forward(self, waveform: Tensor, token_budget: int) -> Tensor:
        if waveform.ndim == 2:
            waveform = waveform[:, None, :]
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError("waveform must have shape [batch, samples] or [batch, 1, samples]")
        features = self.net(waveform)
        tokens = features.transpose(1, 2)
        return adaptive_token_pool(tokens, token_budget)


class VideoEncoder(nn.Module):
    """Sparse keyframe video tokenizer built on the vision encoder."""

    def __init__(self, config: FeatherJEPAConfig) -> None:
        super().__init__()
        self.frame_encoder = VisionEncoder(config)
        self.temporal = nn.Embedding(256, config.latent_width)

    def forward(self, video: Tensor, token_budget: int) -> Tensor:
        if video.ndim != 5:
            raise ValueError("video must have shape [batch, frames, channels, height, width]")
        batch, frames, channels, height, width = video.shape
        per_frame = max(1, token_budget // max(1, frames))
        flat = video.reshape(batch * frames, channels, height, width)
        frame_tokens = self.frame_encoder(flat, per_frame)
        frame_tokens = frame_tokens.reshape(batch, frames, per_frame, -1)

        frame_ids = torch.arange(frames, device=video.device).clamp_max(255)
        temporal = self.temporal(frame_ids)[None, :, None, :]
        tokens = frame_tokens + temporal
        tokens = tokens.reshape(batch, frames * per_frame, -1)
        return adaptive_token_pool(tokens, token_budget)


class SensorEncoder(nn.Module):
    def __init__(self, config: FeatherJEPAConfig) -> None:
        super().__init__()
        width = config.latent_width
        self.net = nn.Sequential(
            nn.Linear(config.sensor_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, sensors: Tensor) -> Tensor:
        if sensors.ndim != 3:
            raise ValueError("sensors must have shape [batch, steps, sensor_dim]")
        return self.net(sensors)


class UniversalLatentAdapter(nn.Module):
    """Project modality tokens into the shared FeatherJEPA latent space."""

    def __init__(self, config: FeatherJEPAConfig) -> None:
        super().__init__()
        width = config.latent_width
        self.max_seq_len = config.max_seq_len
        self.proj = nn.Linear(width, width)
        self.modality = nn.Embedding(config.modality_count, width)
        self.position = nn.Embedding(config.max_seq_len, width)
        self.confidence = nn.Linear(1, width)
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        tokens: Tensor,
        modality: ModalityId,
        position_offset: int = 0,
        confidence: Tensor | None = None,
    ) -> Tensor:
        batch, seq_len, _ = tokens.shape
        positions = torch.arange(position_offset, position_offset + seq_len, device=tokens.device)
        positions = positions.clamp_max(self.max_seq_len - 1)
        modality_ids = torch.full((batch, seq_len), int(modality), dtype=torch.long, device=tokens.device)
        x = self.proj(tokens)
        x = x + self.modality(modality_ids)
        x = x + self.position(positions)[None, :, :]
        if confidence is not None:
            if confidence.ndim == 2:
                confidence = confidence[..., None]
            x = x + self.confidence(confidence.to(dtype=x.dtype))
        return self.norm(x)
