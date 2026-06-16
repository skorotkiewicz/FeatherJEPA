"""End-to-end FeatherJEPA model."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import FeatherJEPAConfig, get_config
from .jepa import JEPAPredictor, MaskSampler, latent_prediction_loss, update_ema
from .layers import ElasticHybridCore
from .modalities import (
    AudioEncoder,
    ModalityId,
    SensorEncoder,
    TextEncoder,
    UniversalLatentAdapter,
    VideoEncoder,
    VisionEncoder,
)
from .runtime import RuntimeSelection


@dataclass
class EncodedInputs:
    tokens: Tensor
    token_ids: Tensor
    attention_mask: Tensor
    modality_ids: Tensor
    text_start: int | None
    text_len: int


@dataclass
class FeatherJEPAOutput:
    logits: Tensor | None
    draft_logits: Tensor | None
    tool_logits: Tensor | None
    retrieval_query: Tensor | None
    safety_logits: Tensor | None
    value: Tensor | None
    hidden_states: Tensor
    loss: Tensor | None = None
    lm_loss: Tensor | None = None
    jepa_loss: Tensor | None = None
    distill_loss: Tensor | None = None
    tool_loss: Tensor | None = None
    safety_loss: Tensor | None = None
    metrics: dict[str, float] = field(default_factory=dict)


class FeatherJEPA(nn.Module):
    """Reference implementation of PLAN.md's edge-native JEPA architecture."""

    def __init__(self, config: FeatherJEPAConfig | None = None) -> None:
        super().__init__()
        self.config = config or get_config("toy")

        self.text = TextEncoder(self.config)
        self.vision = VisionEncoder(self.config)
        self.audio = AudioEncoder(self.config)
        self.video = VideoEncoder(self.config)
        self.sensor = SensorEncoder(self.config)
        self.adapter = UniversalLatentAdapter(self.config)

        self.core = ElasticHybridCore(self.config)
        self.target_core = copy.deepcopy(self.core)
        for parameter in self.target_core.parameters():
            parameter.requires_grad_(False)

        self.mask_sampler = MaskSampler(self.config.jepa_mask_ratio)
        self.latent_mask_token = nn.Parameter(torch.zeros(self.config.latent_width))
        self.jepa_predictor = JEPAPredictor(self.config)

        self.lm_head = nn.Linear(self.config.latent_width, self.config.vocab_size, bias=False)
        self.lm_head.weight = self.text.embedding.weight
        self.draft_head = nn.Linear(
            self.config.latent_width,
            self.config.draft_tokens * self.config.vocab_size,
        )
        self.tool_head = nn.Linear(self.config.latent_width, self.config.num_tool_classes)
        self.retrieval_head = nn.Linear(self.config.latent_width, self.config.retrieval_dim)
        self.safety_head = nn.Linear(self.config.latent_width, self.config.num_safety_classes)
        self.value_head = nn.Linear(self.config.latent_width, self.config.num_value_heads)

    @classmethod
    def from_preset(cls, name: str = "toy", **overrides: object) -> "FeatherJEPA":
        return cls(get_config(name, **overrides))

    def encode_inputs(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        images: Tensor | None = None,
        audio: Tensor | None = None,
        video: Tensor | None = None,
        sensors: Tensor | None = None,
        runtime: RuntimeSelection | None = None,
    ) -> EncodedInputs:
        token_chunks: list[Tensor] = []
        token_id_chunks: list[Tensor] = []
        mask_chunks: list[Tensor] = []
        modality_chunks: list[Tensor] = []
        position_offset = 0
        text_start: int | None = None
        text_len = 0

        def append(tokens: Tensor, modality: ModalityId, token_ids: Tensor | None = None, mask: Tensor | None = None) -> None:
            nonlocal position_offset
            batch, seq_len, _ = tokens.shape
            adapted = self.adapter(tokens, modality, position_offset=position_offset)
            token_chunks.append(adapted)
            if token_ids is None:
                token_ids = torch.zeros(batch, seq_len, dtype=torch.long, device=tokens.device)
            if mask is None:
                mask = torch.ones(batch, seq_len, dtype=torch.bool, device=tokens.device)
            token_id_chunks.append(token_ids)
            mask_chunks.append(mask.bool())
            modality_chunks.append(torch.full((batch, seq_len), int(modality), dtype=torch.long, device=tokens.device))
            position_offset += seq_len

        if images is not None and (runtime is None or runtime.use_vision):
            budget = runtime.visual_token_budget if runtime is not None else self.config.default_visual_tokens
            append(self.vision(images, budget), ModalityId.VISION)

        if audio is not None and (runtime is None or runtime.use_audio):
            budget = runtime.audio_token_budget if runtime is not None else self.config.default_audio_tokens
            append(self.audio(audio, budget), ModalityId.AUDIO)

        if video is not None and (runtime is None or runtime.use_video):
            budget = runtime.video_token_budget if runtime is not None else self.config.default_video_tokens
            append(self.video(video, budget), ModalityId.VIDEO)

        if sensors is not None and (runtime is None or runtime.use_sensor):
            append(self.sensor(sensors), ModalityId.SENSOR)

        if input_ids is not None:
            text_start = sum(chunk.shape[1] for chunk in token_chunks)
            text_len = input_ids.shape[1]
            text_tokens = self.text(input_ids)
            if attention_mask is None:
                attention_mask = input_ids.ne(0)
            append(text_tokens, ModalityId.TEXT, token_ids=input_ids, mask=attention_mask)

        if not token_chunks:
            raise ValueError("at least one input modality must be provided")

        return EncodedInputs(
            tokens=torch.cat(token_chunks, dim=1),
            token_ids=torch.cat(token_id_chunks, dim=1),
            attention_mask=torch.cat(mask_chunks, dim=1),
            modality_ids=torch.cat(modality_chunks, dim=1),
            text_start=text_start,
            text_len=text_len,
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        images: Tensor | None = None,
        audio: Tensor | None = None,
        video: Tensor | None = None,
        sensors: Tensor | None = None,
        runtime: RuntimeSelection | None = None,
        compute_jepa: bool = False,
        time_delta: Tensor | None = None,
        action: Tensor | None = None,
        distill_logits: Tensor | None = None,
        tool_labels: Tensor | None = None,
        safety_labels: Tensor | None = None,
    ) -> FeatherJEPAOutput:
        encoded = self.encode_inputs(input_ids, attention_mask, images, audio, video, sensors, runtime)
        active_layers = runtime.active_layers if runtime is not None else self.config.num_layers
        ffn_fraction = runtime.ffn_fraction if runtime is not None else 1.0

        core_out = self.core(
            encoded.tokens,
            token_ids=encoded.token_ids,
            attention_mask=encoded.attention_mask,
            active_layers=active_layers,
            ffn_fraction=ffn_fraction,
        )
        hidden = core_out.hidden
        logits = self.lm_head(hidden)
        draft_logits = self.draft_head(hidden).view(
            hidden.shape[0],
            hidden.shape[1],
            self.config.draft_tokens,
            self.config.vocab_size,
        )
        pooled = self._pool_last(hidden, encoded.attention_mask)
        tool_logits = self.tool_head(pooled)
        retrieval_query = F.normalize(self.retrieval_head(pooled), dim=-1)
        safety_logits = self.safety_head(pooled)
        value = self.value_head(pooled)

        lm_loss = None
        distill_loss = None
        tool_loss = None
        safety_loss = None
        jepa_loss = None
        metrics: dict[str, float] = {}

        if labels is not None and encoded.text_start is not None:
            text_logits = logits[:, encoded.text_start : encoded.text_start + labels.shape[1], :]
            if text_logits.shape[1] > 1:
                lm_loss = F.cross_entropy(
                    text_logits[:, :-1].contiguous().view(-1, self.config.vocab_size),
                    labels[:, 1:].contiguous().view(-1),
                    ignore_index=-100,
                )
                metrics["lm_loss"] = float(lm_loss.detach().cpu())

        if distill_logits is not None and encoded.text_start is not None:
            text_logits = logits[:, encoded.text_start : encoded.text_start + distill_logits.shape[1], :]
            distill_loss = F.kl_div(
                F.log_softmax(text_logits, dim=-1),
                F.softmax(distill_logits.detach(), dim=-1),
                reduction="batchmean",
            )
            metrics["distill_loss"] = float(distill_loss.detach().cpu())

        if tool_labels is not None:
            tool_loss = F.cross_entropy(tool_logits, tool_labels)
            metrics["tool_loss"] = float(tool_loss.detach().cpu())

        if safety_labels is not None:
            safety_loss = F.cross_entropy(safety_logits, safety_labels)
            metrics["safety_loss"] = float(safety_loss.detach().cpu())

        if compute_jepa:
            mask = self.mask_sampler(encoded.tokens, encoded.attention_mask)
            masked_tokens = torch.where(mask[..., None], self.latent_mask_token.to(encoded.tokens.dtype), encoded.tokens)
            context_out = self.core(
                masked_tokens,
                token_ids=encoded.token_ids,
                attention_mask=encoded.attention_mask,
                active_layers=active_layers,
                ffn_fraction=ffn_fraction,
            )
            with torch.no_grad():
                target_out = self.target_core(
                    encoded.tokens,
                    token_ids=encoded.token_ids,
                    attention_mask=encoded.attention_mask,
                    active_layers=active_layers,
                    ffn_fraction=ffn_fraction,
                )
            pred = self.jepa_predictor(context_out.hidden, mask, time_delta=time_delta, action=action)
            jepa = latent_prediction_loss(pred, target_out.hidden, mask, self.config, encoded.modality_ids)
            jepa_loss = jepa.loss
            metrics.update(jepa.metrics())

        loss = self._weighted_total(lm_loss, jepa_loss, distill_loss, tool_loss, safety_loss)
        if loss is not None:
            metrics["loss"] = float(loss.detach().cpu())

        return FeatherJEPAOutput(
            logits=logits,
            draft_logits=draft_logits,
            tool_logits=tool_logits,
            retrieval_query=retrieval_query,
            safety_logits=safety_logits,
            value=value,
            hidden_states=hidden,
            loss=loss,
            lm_loss=lm_loss,
            jepa_loss=jepa_loss,
            distill_loss=distill_loss,
            tool_loss=tool_loss,
            safety_loss=safety_loss,
            metrics=metrics,
        )

    def _weighted_total(
        self,
        lm_loss: Tensor | None,
        jepa_loss: Tensor | None,
        distill_loss: Tensor | None,
        tool_loss: Tensor | None,
        safety_loss: Tensor | None,
    ) -> Tensor | None:
        terms: list[Tensor] = []
        weights = self.config.loss_weights
        if jepa_loss is not None:
            terms.append(weights.jepa * jepa_loss)
        if distill_loss is not None:
            terms.append(weights.distill * distill_loss)
        if lm_loss is not None:
            terms.append(weights.lm * lm_loss)
        if tool_loss is not None:
            terms.append(weights.tool * tool_loss)
        if safety_loss is not None:
            terms.append(weights.safety * safety_loss)
        if not terms:
            return None
        return torch.stack(terms).sum()

    @staticmethod
    def _pool_last(hidden: Tensor, attention_mask: Tensor) -> Tensor:
        lengths = attention_mask.long().sum(dim=1).clamp_min(1) - 1
        batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[batch_indices, lengths]

    @torch.no_grad()
    def update_target_encoder(self) -> None:
        update_ema(self.target_core, self.core, self.config.ema_decay)

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 64,
        eos_id: int = 2,
        temperature: float = 1.0,
        top_k: int | None = None,
        runtime: RuntimeSelection | None = None,
    ) -> Tensor:
        self.eval()
        generated = input_ids
        for _ in range(max_new_tokens):
            current = generated[:, -self.config.max_seq_len :]
            output = self(input_ids=current, runtime=runtime)
            logits = output.logits[:, -1, :]  # type: ignore[index]
            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits = logits.masked_fill(logits < values[:, [-1]], torch.finfo(logits.dtype).min)
                next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
            if (next_token == eos_id).all():
                break
        return generated

    def count_parameters(self, trainable_only: bool = False) -> int:
        params = self.parameters()
        if trainable_only:
            return sum(parameter.numel() for parameter in params if parameter.requires_grad)
        return sum(parameter.numel() for parameter in params)
