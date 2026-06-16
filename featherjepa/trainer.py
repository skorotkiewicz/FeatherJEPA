"""Training loop for the FeatherJEPA reference implementation."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor
from torch.optim import AdamW

from .config import FeatherJEPAConfig, get_config
from .data import cycle_loader, make_text_loader, synthetic_batch
from .model import FeatherJEPA
from .runtime import DeviceProfile, RuntimeScheduler, RuntimeSelection
from .tokenizer import ByteTokenizer


@dataclass
class TrainingConfig:
    preset: str = "toy"
    steps: int = 100
    batch_size: int = 4
    seq_len: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    device: str = "auto"
    seed: int = 1337
    mixed_precision: bool = True
    elastic_sampling: bool = True
    synthetic_multimodal: bool = False
    log_every: int = 10
    checkpoint_every: int = 0
    output_dir: str = "runs/featherjepa"
    data: tuple[str, ...] = ()


@dataclass
class TrainState:
    step: int = 0
    tokens_seen: int = 0


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


class FeatherTrainer:
    def __init__(
        self,
        model: FeatherJEPA,
        train_config: TrainingConfig,
        tokenizer: ByteTokenizer | None = None,
    ) -> None:
        self.model = model
        self.train_config = train_config
        self.tokenizer = tokenizer or ByteTokenizer(model.config.vocab_size)
        self.device = resolve_device(train_config.device)
        self.model.to(self.device)
        self.optimizer = AdamW(
            (parameter for parameter in self.model.parameters() if parameter.requires_grad),
            lr=train_config.lr,
            weight_decay=train_config.weight_decay,
        )
        self.state = TrainState()
        self.scheduler = RuntimeScheduler(model.config)
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=train_config.mixed_precision and self.device.type == "cuda"
        )

    def train(self) -> TrainState:
        torch.manual_seed(self.train_config.seed)
        random.seed(self.train_config.seed)
        self.model.train()

        loader_iter = None
        if self.train_config.data:
            loader = make_text_loader(
                self.train_config.data,
                self.tokenizer,
                self.train_config.seq_len,
                self.train_config.batch_size,
            )
            loader_iter = cycle_loader(loader)

        self.optimizer.zero_grad(set_to_none=True)
        for step in range(1, self.train_config.steps + 1):
            if loader_iter is None:
                batch = synthetic_batch(
                    self.model.config,
                    self.train_config.batch_size,
                    self.train_config.seq_len,
                    self.device,
                    multimodal=self.train_config.synthetic_multimodal,
                )
            else:
                batch = move_batch(next(loader_iter), self.device)

            runtime = self._sample_runtime() if self.train_config.elastic_sampling else None
            metrics = self.train_step(batch, runtime, step)
            self.state.step = step
            self.state.tokens_seen += int(batch["input_ids"].numel())

            if step == 1 or step % self.train_config.log_every == 0:
                self._log(step, metrics, runtime)
            if self.train_config.checkpoint_every and step % self.train_config.checkpoint_every == 0:
                self.save_checkpoint(Path(self.train_config.output_dir) / f"step_{step:06d}.pt")

        self.save_checkpoint(Path(self.train_config.output_dir) / "last.pt")
        return self.state

    def train_step(
        self,
        batch: dict[str, Tensor],
        runtime: RuntimeSelection | None,
        step: int,
    ) -> dict[str, float]:
        autocast_enabled = self.train_config.mixed_precision and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, enabled=autocast_enabled):
            output = self.model(
                input_ids=batch.get("input_ids"),
                attention_mask=batch.get("attention_mask"),
                labels=batch.get("labels"),
                images=batch.get("images"),
                audio=batch.get("audio"),
                sensors=batch.get("sensors"),
                runtime=runtime,
                compute_jepa=True,
            )
            if output.loss is None:
                raise RuntimeError("training batch produced no loss")
            loss = output.loss / self.train_config.grad_accum_steps

        self.scaler.scale(loss).backward()
        if step % self.train_config.grad_accum_steps == 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.model.update_target_encoder()

        return output.metrics

    def _sample_runtime(self) -> RuntimeSelection:
        mode = random.choices(
            ["battery_saver", "nano", "micro", "edge", "pro"],
            weights=[0.15, 0.25, 0.35, 0.20, 0.05],
            k=1,
        )[0]
        modalities = {"text"}
        if self.train_config.synthetic_multimodal:
            modalities.update({"vision", "audio", "sensor"})
        profile = DeviceProfile(
            available_ram_mb=4096,
            accelerator=self.device.type,
            task_type="training",
            modalities=frozenset(modalities),
        )
        return self.scheduler.select(profile, mode=mode)

    def _log(self, step: int, metrics: dict[str, float], runtime: RuntimeSelection | None) -> None:
        payload = {"step": step, **metrics}
        if runtime is not None:
            payload.update(
                {
                    "mode": runtime.mode,
                    "active_layers": runtime.active_layers,
                    "ffn_fraction": runtime.ffn_fraction,
                }
            )
        print(json.dumps(payload, sort_keys=True), flush=True)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "state": asdict(self.state),
                "model_config": self.model.config.asdict(),
                "training_config": asdict(self.train_config),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path, load_optimizer: bool = True) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        if load_optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if "state" in checkpoint:
            self.state = TrainState(**checkpoint["state"])


def build_trainer(config: TrainingConfig) -> FeatherTrainer:
    model_config = get_config(config.preset)
    model = FeatherJEPA(model_config)
    tokenizer = ByteTokenizer(model_config.vocab_size)
    return FeatherTrainer(model, config, tokenizer)


def train(config: TrainingConfig) -> TrainState:
    return build_trainer(config).train()
