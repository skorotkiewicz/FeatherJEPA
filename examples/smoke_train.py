"""Run a one-step FeatherJEPA smoke training pass."""

from featherjepa.trainer import TrainingConfig, train


if __name__ == "__main__":
    train(
        TrainingConfig(
            preset="toy",
            steps=1,
            batch_size=2,
            seq_len=16,
            synthetic_multimodal=True,
            log_every=1,
            output_dir="runs/featherjepa-smoke",
        )
    )
