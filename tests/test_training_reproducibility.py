# tests/test_training_reproducibility.py

import csv

import pytest
import torch

from src import train as train_module


def get_first_epoch_losses(output_dir):
    """
    Run training for one epoch and return
    the first-epoch training and validation losses.
    """

    train_module.run_training(
        latent_dim=2,
        beta=1.0,
        epochs=1,
        learning_rate=0.001,
        batch_size=128,
        seed=1002,
        output_dir=str(output_dir)
    )

    log_path = output_dir / "training_log.csv"

    with open(log_path, "r", newline="") as file:
        reader = csv.DictReader(file)
        first_epoch = next(reader)

    return (
        float(first_epoch["train_total_loss"]),
        float(first_epoch["val_total_loss"])
    )


def test_same_seed_produces_same_first_epoch_loss(
    tmp_path,
    monkeypatch
):
    """
    Two runs with the same seed should produce
    the same first-epoch training and validation losses.
    """

    # Use CPU for consistent reproducibility testing.
    monkeypatch.setattr(
        train_module,
        "get_device",
        lambda: torch.device("cpu")
    )

    # First training run
    loss_run_1 = get_first_epoch_losses(
        tmp_path / "run_1"
    )

    # Second training run with exactly the same settings
    loss_run_2 = get_first_epoch_losses(
        tmp_path / "run_2"
    )

    # Compare training losses
    assert loss_run_1[0] == pytest.approx(
        loss_run_2[0],
        rel=1e-7,
        abs=1e-6
    )

    # Compare validation losses
    assert loss_run_1[1] == pytest.approx(
        loss_run_2[1],
        rel=1e-7,
        abs=1e-6
    )