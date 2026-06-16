# FeatherJEPA

Reference Python implementation of the architecture described in `PLAN.md`.

This is a research scaffold, not a pretrained foundation model. It implements
the architecture and training mechanics so you can run smoke tests, train small
models, and scale presets upward when hardware and data are available.

## What Is Implemented

- Byte-fallback tokenizer for dependency-free text experiments.
- Conditional text, vision, audio, video, and sensor encoders.
- Universal latent adapter with modality and position embeddings.
- Elastic hybrid core with recurrent memory mixers, local attention, global
  anchor attention, nested SwiGLU FFNs, and factorized PLE embeddings.
- JEPA masked latent prediction with EMA target encoder.
- Latent losses: cosine prediction, variance, covariance, temporal consistency,
  and cross-modal alignment.
- LM head with tied input/output embeddings.
- Multi-token draft head, tool head, retrieval-query head, safety head, and
  value head.
- Device-aware runtime scheduler for active depth, FFN width, token budgets,
  modality loading, quantization mode, and draft decoding.
- Training loop with mixed LM + JEPA loss, elastic subpath sampling,
  checkpointing, synthetic batches, and simple text-file datasets.
- Opt-in fake-quantization helpers for QAT experiments.
- LoRA-style personalization adapters for local fine-tuning.
- Evaluation helpers for average losses and edge latency/token throughput.

## Install

This project targets Python 3.11.

```bash
uv venv --python 3.11
uv sync --extra cpu
```

For CUDA GPU wheels, use:

```bash
uv venv --python 3.11
uv sync --extra gpu
```

## Inspect Presets

```bash
uv run python -m featherjepa config --list
uv run python -m featherjepa config --preset toy
uv run python -m featherjepa params --preset toy
```

Available presets: `toy`, `nano`, `micro`, `edge`, `pro`.

Use `toy` for local smoke tests. The larger presets reflect the plan's intended
shapes and can require substantial memory.

## Smoke Train

```bash
uv run python -m featherjepa smoke --synthetic-multimodal
```

This runs one tiny batch with text, image, audio, and sensor inputs and writes a
checkpoint under `runs/featherjepa-smoke/last.pt`.

## Train

Synthetic text-only:

```bash
uv run python -m featherjepa train --preset toy --steps 100 --batch-size 4 --seq-len 64
```

Synthetic multimodal:

```bash
uv run python -m featherjepa train --preset toy --steps 100 --synthetic-multimodal
```

Text files:

```bash
uv run python -m featherjepa train --preset toy --data data/train.txt --steps 1000
```

## Generate

```bash
uv run python -m featherjepa generate runs/featherjepa/last.pt --prompt "Hello"
```

## Notes

- `PLAN.md` targets very large training runs. This repository implements the
  mechanics, but real quality requires real pretraining data and compute.
- The default tokenizer is deliberately simple. Replace it with a production
  multilingual tokenizer before serious language training.
- The vision, audio, and video encoders are compact reference modules. They are
  designed to be swapped for stronger pretrained encoders when available.
