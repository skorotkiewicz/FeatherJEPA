"""Command-line entry points for FeatherJEPA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NoReturn

from .config import FeatherJEPAConfig, LossWeights, get_config, list_presets
from .tokenizer import ByteTokenizer


def _missing_torch(exc: ModuleNotFoundError) -> NoReturn:
    if exc.name == "torch":
        raise SystemExit("PyTorch is required for this command. Install with: pip install -r requirements.txt")
    raise exc


def _config_from_checkpoint_dict(data: dict) -> FeatherJEPAConfig:
    values = dict(data)
    loss_values = values.pop("loss_weights", {})
    return FeatherJEPAConfig(**values, loss_weights=LossWeights(**loss_values))


def cmd_config(args: argparse.Namespace) -> None:
    if args.list:
        print("\n".join(list_presets()))
        return
    config = get_config(args.preset)
    print(json.dumps(config.asdict(), indent=2, sort_keys=True))


def cmd_params(args: argparse.Namespace) -> None:
    try:
        from .model import FeatherJEPA
    except ModuleNotFoundError as exc:
        _missing_torch(exc)
    model = FeatherJEPA.from_preset(args.preset)
    payload = {
        "preset": args.preset,
        "parameters": model.count_parameters(),
        "trainable_parameters": model.count_parameters(trainable_only=True),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


def cmd_train(args: argparse.Namespace) -> None:
    try:
        from .trainer import TrainingConfig, train
    except ModuleNotFoundError as exc:
        _missing_torch(exc)
    config = TrainingConfig(
        preset=args.preset,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        grad_accum_steps=args.grad_accum_steps,
        device=args.device,
        mixed_precision=not args.no_mixed_precision,
        elastic_sampling=not args.no_elastic_sampling,
        synthetic_multimodal=args.synthetic_multimodal,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        output_dir=args.output_dir,
        data=tuple(args.data or ()),
    )
    train(config)


def cmd_smoke(args: argparse.Namespace) -> None:
    args = replace_namespace(args, steps=1, batch_size=2, seq_len=16, checkpoint_every=0)
    cmd_train(args)


def replace_namespace(namespace: argparse.Namespace, **updates: object) -> argparse.Namespace:
    values = vars(namespace).copy()
    values.update(updates)
    return argparse.Namespace(**values)


def cmd_generate(args: argparse.Namespace) -> None:
    try:
        import torch

        from .model import FeatherJEPA
    except ModuleNotFoundError as exc:
        _missing_torch(exc)

    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model_config = _config_from_checkpoint_dict(checkpoint["model_config"])
    model = FeatherJEPA(model_config).to(args.device)
    model.load_state_dict(checkpoint["model"])
    tokenizer = ByteTokenizer(model_config.vocab_size)
    ids = torch.tensor([tokenizer.encode(args.prompt, add_eos=False)], dtype=torch.long, device=args.device)
    output = model.generate(
        ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_id=tokenizer.eos_id,
    )
    print(tokenizer.decode(output[0].tolist()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="featherjepa", description="FeatherJEPA reference implementation")
    sub = parser.add_subparsers(dest="command", required=True)

    config = sub.add_parser("config", help="print or list configuration presets")
    config.add_argument("--preset", default="toy", choices=list_presets())
    config.add_argument("--list", action="store_true")
    config.set_defaults(func=cmd_config)

    params = sub.add_parser("params", help="count parameters for a preset")
    params.add_argument("--preset", default="toy", choices=list_presets())
    params.set_defaults(func=cmd_params)

    train = sub.add_parser("train", help="train from synthetic batches or text files")
    train.add_argument("--preset", default="toy", choices=list_presets())
    train.add_argument("--steps", type=int, default=100)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--seq-len", type=int, default=64)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=0.1)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--grad-accum-steps", type=int, default=1)
    train.add_argument("--device", default="auto")
    train.add_argument("--no-mixed-precision", action="store_true")
    train.add_argument("--no-elastic-sampling", action="store_true")
    train.add_argument("--synthetic-multimodal", action="store_true")
    train.add_argument("--log-every", type=int, default=10)
    train.add_argument("--checkpoint-every", type=int, default=0)
    train.add_argument("--output-dir", default="runs/featherjepa")
    train.add_argument("--data", nargs="*", help="optional newline-separated text files")
    train.set_defaults(func=cmd_train)

    smoke = sub.add_parser("smoke", help="run one tiny synthetic training step")
    smoke.add_argument("--preset", default="toy", choices=list_presets())
    smoke.add_argument("--lr", type=float, default=3e-4)
    smoke.add_argument("--weight-decay", type=float, default=0.1)
    smoke.add_argument("--grad-clip", type=float, default=1.0)
    smoke.add_argument("--grad-accum-steps", type=int, default=1)
    smoke.add_argument("--device", default="auto")
    smoke.add_argument("--no-mixed-precision", action="store_true")
    smoke.add_argument("--no-elastic-sampling", action="store_true")
    smoke.add_argument("--synthetic-multimodal", action="store_true")
    smoke.add_argument("--log-every", type=int, default=1)
    smoke.add_argument("--output-dir", default="runs/featherjepa-smoke")
    smoke.add_argument("--data", nargs="*")
    smoke.set_defaults(func=cmd_smoke)

    generate = sub.add_parser("generate", help="generate text from a checkpoint")
    generate.add_argument("checkpoint", type=Path)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--device", default="cpu")
    generate.add_argument("--max-new-tokens", type=int, default=64)
    generate.add_argument("--temperature", type=float, default=0.8)
    generate.add_argument("--top-k", type=int)
    generate.set_defaults(func=cmd_generate)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
