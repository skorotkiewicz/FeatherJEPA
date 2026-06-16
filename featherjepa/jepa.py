"""JEPA predictor, mask sampling, EMA update, and latent losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import FeatherJEPAConfig
from .layers import RMSNorm


class MaskSampler:
    def __init__(self, mask_ratio: float) -> None:
        self.mask_ratio = mask_ratio

    def __call__(self, tokens: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        batch, seq_len, _ = tokens.shape
        valid = torch.ones(batch, seq_len, dtype=torch.bool, device=tokens.device)
        if attention_mask is not None:
            valid = attention_mask.bool()
        mask = (torch.rand(batch, seq_len, device=tokens.device) < self.mask_ratio) & valid

        # Guarantee at least one target token for every non-empty sample.
        for row in range(batch):
            if valid[row].any() and not mask[row].any():
                choices = valid[row].nonzero(as_tuple=False).flatten()
                chosen = choices[torch.randint(0, choices.numel(), (1,), device=tokens.device)]
                mask[row, chosen] = True
        return mask


class JEPAPredictor(nn.Module):
    """Small predictor from visible context states to hidden/future states."""

    def __init__(self, config: FeatherJEPAConfig) -> None:
        super().__init__()
        width = config.latent_width
        hidden = int(width * config.jepa_predictor_multiplier)
        layers: list[nn.Module] = []
        for index in range(config.jepa_predictor_layers):
            in_dim = width if index == 0 else hidden
            layers.extend([RMSNorm(in_dim), nn.Linear(in_dim, hidden), nn.SiLU()])
        layers.extend([nn.Linear(hidden, width)])
        self.net = nn.Sequential(*layers)
        self.mask_token = nn.Parameter(torch.zeros(width))
        self.time_delta = nn.Linear(1, width)
        self.action = nn.Linear(width, width)

    def forward(
        self,
        context_hidden: Tensor,
        target_mask: Tensor,
        time_delta: Tensor | None = None,
        action: Tensor | None = None,
    ) -> Tensor:
        x = context_hidden + target_mask[..., None].to(context_hidden.dtype) * self.mask_token
        if time_delta is not None:
            if time_delta.ndim == 2:
                time_delta = time_delta[..., None]
            x = x + self.time_delta(time_delta.to(dtype=x.dtype))
        if action is not None:
            if action.ndim == 2:
                action = action[:, None, :]
            x = x + self.action(action.to(dtype=x.dtype))
        return self.net(x)


@dataclass
class JEPALossOutput:
    loss: Tensor
    cosine: Tensor
    variance: Tensor
    covariance: Tensor
    temporal: Tensor
    cross_modal: Tensor

    def metrics(self) -> dict[str, float]:
        return {
            "jepa_loss": float(self.loss.detach().cpu()),
            "jepa_cosine": float(self.cosine.detach().cpu()),
            "jepa_variance": float(self.variance.detach().cpu()),
            "jepa_covariance": float(self.covariance.detach().cpu()),
            "jepa_temporal": float(self.temporal.detach().cpu()),
            "jepa_cross_modal": float(self.cross_modal.detach().cpu()),
        }


def update_ema(target: nn.Module, source: nn.Module, decay: float) -> None:
    """EMA-update target encoder parameters from the context encoder."""

    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters(), strict=True):
            target_param.mul_(decay).add_(source_param, alpha=1.0 - decay)
        for target_buffer, source_buffer in zip(target.buffers(), source.buffers(), strict=True):
            target_buffer.copy_(source_buffer)


def _masked_values(values: Tensor, mask: Tensor) -> Tensor:
    selected = values[mask]
    if selected.numel() == 0:
        return values.reshape(-1, values.shape[-1])
    return selected


def variance_regularizer(values: Tensor, target_std: float) -> Tensor:
    if values.shape[0] <= 1:
        return values.new_zeros(())
    std = torch.sqrt(values.float().var(dim=0, unbiased=False) + 1e-4)
    return F.relu(target_std - std).mean().to(dtype=values.dtype)


def covariance_regularizer(values: Tensor) -> Tensor:
    if values.shape[0] <= 1:
        return values.new_zeros(())
    values = values.float()
    values = values - values.mean(dim=0, keepdim=True)
    cov = values.T @ values / max(1, values.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag.pow(2).sum() / values.shape[-1]).to(dtype=values.dtype)


def temporal_consistency_loss(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    if pred.shape[1] <= 1:
        return pred.new_zeros(())
    pair_mask = mask[:, 1:] | mask[:, :-1]
    pred_delta = pred[:, 1:] - pred[:, :-1]
    target_delta = target[:, 1:] - target[:, :-1]
    selected_pred = _masked_values(pred_delta, pair_mask)
    selected_target = _masked_values(target_delta.detach(), pair_mask)
    return (1.0 - F.cosine_similarity(selected_pred, selected_target, dim=-1)).mean()


def cross_modal_alignment_loss(values: Tensor, modality_ids: Tensor | None, mask: Tensor) -> Tensor:
    if modality_ids is None:
        return values.new_zeros(())
    losses: list[Tensor] = []
    for batch_index in range(values.shape[0]):
        present = modality_ids[batch_index][mask[batch_index]].unique()
        if present.numel() < 2:
            continue
        centers = []
        for modality in present:
            select = mask[batch_index] & (modality_ids[batch_index] == modality)
            if select.any():
                centers.append(values[batch_index, select].mean(dim=0))
        if len(centers) >= 2:
            stacked = F.normalize(torch.stack(centers), dim=-1)
            similarity = stacked @ stacked.T
            losses.append(1.0 - similarity.triu(diagonal=1).sum() / (len(centers) * (len(centers) - 1) / 2))
    if not losses:
        return values.new_zeros(())
    return torch.stack(losses).mean()


def latent_prediction_loss(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    config: FeatherJEPAConfig,
    modality_ids: Tensor | None = None,
) -> JEPALossOutput:
    pred_values = _masked_values(pred, mask)
    target_values = _masked_values(target.detach(), mask)

    cosine = (1.0 - F.cosine_similarity(pred_values, target_values, dim=-1)).mean()
    variance = variance_regularizer(pred_values, config.variance_target)
    covariance = covariance_regularizer(pred_values)
    temporal = temporal_consistency_loss(pred, target.detach(), mask)
    cross_modal = cross_modal_alignment_loss(pred, modality_ids, mask)

    loss = (
        cosine
        + variance
        + config.covariance_weight * covariance
        + config.temporal_weight * temporal
        + config.cross_modal_weight * cross_modal
    )
    return JEPALossOutput(loss, cosine, variance, covariance, temporal, cross_modal)
