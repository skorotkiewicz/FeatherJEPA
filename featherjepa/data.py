"""Datasets and batch helpers for FeatherJEPA training."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .config import FeatherJEPAConfig
from .tokenizer import ByteTokenizer


class TextLineDataset(Dataset[dict[str, Tensor]]):
    """Tokenize newline-separated text into fixed-length LM chunks."""

    def __init__(
        self,
        paths: str | Path | Iterable[str | Path],
        tokenizer: ByteTokenizer,
        seq_len: int,
    ) -> None:
        if isinstance(paths, (str, Path)):
            paths = [paths]
        self.seq_len = seq_len
        self.examples: list[list[int]] = []
        for path in paths:
            with Path(path).open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    ids = tokenizer.encode(line)
                    for start in range(0, max(1, len(ids) - 1), seq_len):
                        chunk = ids[start : start + seq_len]
                        if len(chunk) >= 2:
                            self.examples.append(chunk)
        if not self.examples:
            raise ValueError("no training examples were found")
        self.pad_id = tokenizer.pad_id

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        ids = self.examples[index]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


def collate_text(batch: list[dict[str, Tensor]], pad_id: int = 0) -> dict[str, Tensor]:
    max_len = max(item["input_ids"].numel() for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.bool)
    for row, item in enumerate(batch):
        ids = item["input_ids"]
        input_ids[row, : ids.numel()] = ids
        attention_mask[row, : ids.numel()] = True
    labels = input_ids.clone()
    labels[~attention_mask] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def make_text_loader(
    paths: str | Path | Iterable[str | Path],
    tokenizer: ByteTokenizer,
    seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader[dict[str, Tensor]]:
    dataset = TextLineDataset(paths, tokenizer, seq_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_text(batch, tokenizer.pad_id),
    )


def synthetic_batch(
    config: FeatherJEPAConfig,
    batch_size: int,
    seq_len: int,
    device: torch.device | str,
    multimodal: bool = False,
) -> dict[str, Tensor]:
    """Create a deterministic-shape random batch for smoke training."""

    vocab_hi = min(config.vocab_size, 260)
    input_ids = torch.randint(4, vocab_hi, (batch_size, seq_len), device=device)
    input_ids[:, 0] = 1
    input_ids[:, -1] = 2
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
    labels = input_ids.clone()
    batch: dict[str, Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

    if multimodal:
        batch["images"] = torch.randn(batch_size, 3, 64, 64, device=device)
        batch["audio"] = torch.randn(batch_size, 1600, device=device)
        batch["sensors"] = torch.randn(batch_size, 8, config.sensor_dim, device=device)
    return batch


def cycle_loader(loader: Iterable[dict[str, Tensor]]) -> Iterator[dict[str, Tensor]]:
    while True:
        for batch in loader:
            yield batch
