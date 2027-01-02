import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from src.data import final_test_loader
from src.model import VAE
from src.eval import evaluate
from src.train import set_seed


EVALUATION_SEED = 1002


def select_best_model(results_dir):

    # Model selection uses validation results only.

    summary_path = results_dir / "summary.csv"

    with summary_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    unique_runs = {}

    for row in rows:
        unique_runs.setdefault(row["run"], row)

    best = min(
        unique_runs.values(),
        key=lambda row: float(row["negative_elbo"])
    )

    return best


def verify_metrics(metrics, beta):

    recon = metrics["reconstruction_loss"]
    kl = metrics["kl_divergence"]
    neg_elbo = metrics["negative_elbo"]

    assert metrics["num_images"] == 10000, (
        "Expected exactly 10,000 test images."
    )

    assert all(
        math.isfinite(metrics[key])
        for key in [
            "reconstruction_loss",
            "kl_divergence",
            "negative_elbo",
            "total_loss",
            "elbo"
        ]
    ), "Non-finite metric detected."

    assert math.isclose(
        neg_elbo,
        recon + kl,
        abs_tol=1e-4
    ), "Negative ELBO verification failed."

    assert math.isclose(
        metrics["total_loss"],
        recon + beta * kl,
        abs_tol=1e-4
    ), "Training objective verification failed."

    assert math.isclose(
        metrics["elbo"],
        -neg_elbo,
        abs_tol=1e-4
    ), "ELBO sign verification failed."

    assert math.isclose(
        sum(metrics["kl_per_dimension"]),
        kl,
        abs_tol=1e-4
    ), "Per-dimension KL verification failed."

    print("All metric consistency checks: PASSED")


def run_final_evaluation(results_dir):

    results_dir = Path(results_dir).resolve()

    # ========================================
    # 1. Select model from validation metrics
    # ========================================

    selected = select_best_model(results_dir)

    latent_dim = int(selected["latent_dim"])
    beta = float(selected["beta"])
    seed = int(selected["seed"])
    epochs = int(selected["epochs"])

    run_name = selected["run"]

    checkpoint_path = (
        results_dir
        / "models"
        / run_name
        / "vae_model.pt"
    )

    print("=" * 60)
    print("FINAL MODEL SELECTION")
    print("=" * 60)

    print("Selection rule: Lowest validation negative ELBO")
    print(f"Selected run: {run_name}")
    print(f"Latent dimension: {latent_dim}")
    print(f"Beta: {beta}")
    print(f"Training seed: {seed}")
    print(f"Epochs: {epochs}")

    print(
        "Validation negative ELBO:",
        selected["negative_elbo"]
    )

    # ========================================
    # 2. Load the saved checkpoint
    # ========================================

    device = torch.device("cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    assert int(checkpoint["latent_dim"]) == latent_dim
    assert float(checkpoint["beta"]) == beta
    assert int(checkpoint["seed"]) == seed
    assert int(checkpoint["epochs"]) == epochs

    model = VAE(latent_dim=latent_dim).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint loaded successfully.")

    # ========================================
    # 3. Evaluate held-out test images
    # ========================================

    test_loader = final_test_loader(
        batch_size=128
    )

    set_seed(EVALUATION_SEED)

    print("\nEvaluating held-out Fashion-MNIST test set...")

    metrics = evaluate(
        model,
        test_loader,
        device=device,
        beta=beta
    )

    # ========================================
    # 4. Verify mathematical consistency
    # ========================================

    verify_metrics(metrics, beta)

    assert len(
        metrics["kl_per_dimension"]
    ) == latent_dim

    # ========================================
    # 5. Archive final results
    # ========================================

    checkpoint_hash = hashlib.sha256(
        checkpoint_path.read_bytes()
    ).hexdigest()

    record = {
        "dataset": "Fashion-MNIST",
        "split": "held-out test",
        "num_images": metrics["num_images"],
        "selected_run": run_name,
        "selection_rule": "Lowest validation negative ELBO",
        "latent_dim": latent_dim,
        "beta": beta,
        "training_seed": seed,
        "evaluation_seed": EVALUATION_SEED,
        "epochs": epochs,
        "device": str(device),
        "units": "nats per image",
        "checkpoint_sha256": checkpoint_hash,
        "validation_negative_elbo": float(
            selected["negative_elbo"]
        ),
        "reconstruction_loss": metrics[
            "reconstruction_loss"
        ],
        "kl_divergence": metrics[
            "kl_divergence"
        ],
        "negative_elbo": metrics[
            "negative_elbo"
        ],
        "elbo": metrics["elbo"],
        "total_loss": metrics["total_loss"],
        "kl_per_dimension": metrics[
            "kl_per_dimension"
        ]
    }

    json_path = (
        results_dir / "final_test_metrics.json"
    )

    with json_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(record, file, indent=4)

    csv_record = record.copy()

    csv_record["kl_per_dimension"] = json.dumps(
        record["kl_per_dimension"]
    )

    csv_path = (
        results_dir / "final_test_metrics.csv"
    )

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(csv_record.keys())
        )

        writer.writeheader()
        writer.writerow(csv_record)

    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 60)

    print(json.dumps(record, indent=4))

    print(f"\nJSON saved: {json_path}")
    print(f"CSV saved: {csv_path}")

    return record


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate the validation-selected VAE."
    )

    parser.add_argument(
        "--results-dir",
        required=True
    )

    args = parser.parse_args()

    run_final_evaluation(args.results_dir)