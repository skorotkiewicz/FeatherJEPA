"""Evaluation and edge-metric helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor

from .model import FeatherJEPA
from .trainer import move_batch


@dataclass
class EvalResult:
    loss: float
    lm_loss: float
    jepa_loss: float
    batches: int
    tokens: int


@dataclass
class BenchmarkResult:
    latency_ms: float
    tokens_per_second: float
    peak_memory_mb: float | None


@torch.no_grad()
def evaluate(
    model: FeatherJEPA,
    batches: Iterable[dict[str, Tensor]],
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
    compute_jepa: bool = True,
) -> EvalResult:
    device = torch.device(device)
    model.to(device)
    model.eval()
    total_loss = 0.0
    total_lm = 0.0
    total_jepa = 0.0
    count = 0
    tokens = 0
    for batch in batches:
        batch = move_batch(batch, device)
        output = model(
            input_ids=batch.get("input_ids"),
            attention_mask=batch.get("attention_mask"),
            labels=batch.get("labels"),
            images=batch.get("images"),
            audio=batch.get("audio"),
            video=batch.get("video"),
            sensors=batch.get("sensors"),
            compute_jepa=compute_jepa,
        )
        count += 1
        tokens += int(batch["input_ids"].numel()) if "input_ids" in batch else 0
        if output.loss is not None:
            total_loss += float(output.loss.detach().cpu())
        if output.lm_loss is not None:
            total_lm += float(output.lm_loss.detach().cpu())
        if output.jepa_loss is not None:
            total_jepa += float(output.jepa_loss.detach().cpu())
        if max_batches is not None and count >= max_batches:
            break
    divisor = max(1, count)
    return EvalResult(
        loss=total_loss / divisor,
        lm_loss=total_lm / divisor,
        jepa_loss=total_jepa / divisor,
        batches=count,
        tokens=tokens,
    )


@torch.no_grad()
def benchmark_forward(
    model: FeatherJEPA,
    batch: dict[str, Tensor],
    device: torch.device | str = "cpu",
    warmup: int = 2,
    iterations: int = 10,
) -> BenchmarkResult:
    device = torch.device(device)
    model.to(device)
    model.eval()
    batch = move_batch(batch, device)
    forward_batch = {key: value for key, value in batch.items() if key != "labels"}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        model(**forward_batch, compute_jepa=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(iterations):
        model(**forward_batch, compute_jepa=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    token_count = int(batch["input_ids"].numel()) if "input_ids" in batch else 1
    latency_ms = elapsed * 1000.0 / max(1, iterations)
    peak_memory = None
    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    return BenchmarkResult(
        latency_ms=latency_ms,
        tokens_per_second=token_count * iterations / max(elapsed, 1e-9),
        peak_memory_mb=peak_memory,
    )
