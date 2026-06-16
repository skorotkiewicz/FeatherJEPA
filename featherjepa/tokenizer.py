"""A tiny byte-fallback tokenizer for the reference implementation.

This is not a production tokenizer. It exists so the model, trainer, and CLI
can run without external tokenizer files. Larger deployments should replace it
with a multilingual tokenizer matching the selected vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecialTokens:
    pad: int = 0
    bos: int = 1
    eos: int = 2
    unk: int = 3
    byte_offset: int = 4
    image: int = 260
    audio: int = 261
    video: int = 262
    sensor: int = 263
    tool: int = 264
    state: int = 265


class ByteTokenizer:
    """UTF-8 byte tokenizer with stable special token ids."""

    def __init__(self, vocab_size: int = 512, special: SpecialTokens | None = None) -> None:
        self.vocab_size = vocab_size
        self.special = special or SpecialTokens()
        required = self.special.byte_offset + 256
        if vocab_size < required:
            raise ValueError(f"vocab_size must be at least {required} for byte fallback")

    @property
    def pad_id(self) -> int:
        return self.special.pad

    @property
    def bos_id(self) -> int:
        return self.special.bos

    @property
    def eos_id(self) -> int:
        return self.special.eos

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.special.bos)
        ids.extend(self.special.byte_offset + b for b in text.encode("utf-8", errors="replace"))
        if add_eos:
            ids.append(self.special.eos)
        return [token if token < self.vocab_size else self.special.unk for token in ids]

    def decode(self, ids: list[int] | tuple[int, ...], skip_special: bool = True) -> str:
        raw = bytearray()
        specials = set(vars(self.special).values())
        for token in ids:
            if skip_special and token in specials:
                continue
            value = token - self.special.byte_offset
            if 0 <= value <= 255:
                raw.append(value)
        return raw.decode("utf-8", errors="replace")

    def pad(self, sequences: list[list[int]], multiple_of: int | None = None) -> tuple[list[list[int]], list[list[int]]]:
        if not sequences:
            return [], []
        max_len = max(len(seq) for seq in sequences)
        if multiple_of:
            max_len = ((max_len + multiple_of - 1) // multiple_of) * multiple_of
        padded: list[list[int]] = []
        mask: list[list[int]] = []
        for seq in sequences:
            pad_len = max_len - len(seq)
            padded.append(seq + [self.pad_id] * pad_len)
            mask.append([1] * len(seq) + [0] * pad_len)
        return padded, mask
