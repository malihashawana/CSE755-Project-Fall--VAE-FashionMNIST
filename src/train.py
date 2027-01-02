
# src/train.py
# Sumaiya's implementation: T09 - Training and Logging

import random
import time
import csv
import json
import argparse
from pathlib import Path

import numpy as np
import torch

from src.model import VAE
from src.data import train_val_loaders
from src.loss import loss_components
from src.eval import evaluate


# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

def set_seed(seed=1002):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================
# 2. DEVICE SELECTION
# ==========================================

def get_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ==========================================
# 3. TRAINING FOR ONE EPOCH
# ==========================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    beta=1.0
):

    model.train()

    totals = {
        "total_loss": 0.0,
        "reconstruction_loss": 0.0,
        "kl_divergence": 0.0,
        "weighted_kl": 0.0,
    }

    total_kl_per_dim = None
    total_images = 0

    for images, _ in loader:

        images = images.to(device)
        batch_size = images.size(0)

        # Forward pass
        logits, mu, logvar = model(images)

        # Calculate loss components
        losses = loss_components(
            logits,
            images,
            mu,
            logvar,
            beta=beta
        )

        total_loss = losses["total_loss"]

        # Backpropagation
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Accumulate metrics
        for key in totals:

            totals[key] += (
                losses[key].detach().item() * batch_size
            )

        batch_kl = (
            losses["kl_per_dimension"]
            .detach()
            .cpu()
            * batch_size
        )

        if total_kl_per_dim is None:
            total_kl_per_dim = batch_kl
        else:
            total_kl_per_dim += batch_kl

        total_images += batch_size

    if total_images == 0:
        raise ValueError("Training loader is empty.")

    metrics = {
        key: value / total_images
        for key, value in totals.items()
    }

    metrics["kl_per_dimension"] = (
        total_kl_per_dim / total_images
    ).tolist()

    metrics["num_images"] = total_images

    return metrics


# ==========================================
# 4. COMPLETE TRAINING PIPELINE
# ==========================================

def run_training(
    latent_dim=2,
    beta=1.0,
    epochs=10,
    learning_rate=0.001,
    batch_size=128,
    seed=1002,
    output_dir="outputs"
):

    # Reproducibility
    set_seed(seed)

    # Select device
    device = get_device()

    print("=" * 60)
    print("VAE TRAINING")
    print("=" * 60)

    print(f"Device: {device}")
    print(f"Seed: {seed}")
    print(f"Latent dimension: {latent_dim}")
    print(f"Beta: {beta}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Batch size: {batch_size}")

    # Load dataset
    train_loader, val_loader = train_val_loaders(
        seed=seed,
        batch_size=batch_size,
        split_seed=1002
    )

    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")

    # Initialize model
    model = VAE(latent_dim=latent_dim).to(device)

    # Adam optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / "training_log.csv"

    total_start = time.perf_counter()

    # ======================================
    # EPOCH LOOP
    # ======================================

    with open(csv_path, "w", newline="") as file:

        fieldnames = [
            "epoch",
            "train_total_loss",
            "train_reconstruction_loss",
            "train_kl_divergence",
            "train_weighted_kl",
            "val_total_loss",
            "val_reconstruction_loss",
            "val_kl_divergence",
            "val_weighted_kl",
            "train_kl_per_dimension",
            "val_kl_per_dimension",
            "epoch_time_seconds"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for epoch in range(1, epochs + 1):

            epoch_start = time.perf_counter()

            # Training
            train_metrics = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                beta
            )

            # Validation
            val_metrics = evaluate(
                model,
                val_loader,
                device=device,
                beta=beta
            )

            epoch_time = (
                time.perf_counter() - epoch_start
            )

            # Store epoch metrics
            row = {
                "epoch": epoch,

                "train_total_loss":
                    train_metrics["total_loss"],

                "train_reconstruction_loss":
                    train_metrics["reconstruction_loss"],

                "train_kl_divergence":
                    train_metrics["kl_divergence"],

                "train_weighted_kl":
                    train_metrics["weighted_kl"],

                "val_total_loss":
                    val_metrics["total_loss"],

                "val_reconstruction_loss":
                    val_metrics["reconstruction_loss"],

                "val_kl_divergence":
                    val_metrics["kl_divergence"],

                "val_weighted_kl":
                    val_metrics["weighted_kl"],

                "train_kl_per_dimension":
                    json.dumps(
                        train_metrics["kl_per_dimension"]
                    ),

                "val_kl_per_dimension":
                    json.dumps(
                        val_metrics["kl_per_dimension"]
                    ),

                "epoch_time_seconds": epoch_time
            }

            writer.writerow(row)
            file.flush()

            # Display results
            print(f"\nEpoch {epoch}/{epochs}")
            print("-" * 45)

            print(
                f"Train Loss: "
                f"{train_metrics['total_loss']:.4f}"
            )

            print(
                f"Train Reconstruction: "
                f"{train_metrics['reconstruction_loss']:.4f}"
            )

            print(
                f"Train KL: "
                f"{train_metrics['kl_divergence']:.4f}"
            )

            print(
                f"Validation Loss: "
                f"{val_metrics['total_loss']:.4f}"
            )

            print(
                f"Validation Reconstruction: "
                f"{val_metrics['reconstruction_loss']:.4f}"
            )

            print(
                f"Validation KL: "
                f"{val_metrics['kl_divergence']:.4f}"
            )

            print(
                f"Train KL per dimension: "
                f"{train_metrics['kl_per_dimension']}"
            )

            print(
                f"Validation KL per dimension: "
                f"{val_metrics['kl_per_dimension']}"
            )

            print(f"Epoch time: {epoch_time:.2f} seconds")

    # ======================================
    # SAVE MODEL
    # ======================================

    total_time = time.perf_counter() - total_start

    checkpoint_path = output_path / "vae_model.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "latent_dim": latent_dim,
            "beta": beta,
            "seed": seed,
            "epochs": epochs
        },
        checkpoint_path
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Device used: {device}")
    print(f"Total training time: {total_time:.2f} seconds")
    print(f"Training log: {csv_path}")
    print(f"Model checkpoint: {checkpoint_path}")

    return model


# ==========================================
# 5. COMMAND LINE EXECUTION
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--latent-dim", type=int, default=2)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1002)
    parser.add_argument("--output-dir", default="outputs")

    args = parser.parse_args()

    run_training(
        latent_dim=args.latent_dim,
        beta=args.beta,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=args.output_dir
    )
