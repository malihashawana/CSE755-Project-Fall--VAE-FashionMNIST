import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from shutil import copy2

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import save_image

from src.data import train_val_loaders
from src.train import run_training, set_seed
from src.eval import (
    evaluate,
    save_reconstructions,
    save_prior_samples,
    extract_posterior_means,
)


ROOT = Path(__file__).resolve().parent
GROUP_SEED = 1002


def write_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def load_config(experiment):
    path = ROOT / "configs" / f"experiment_{experiment}.json"

    with path.open(encoding="utf-8") as file:
        return json.load(file)


class ExperimentRunner:

    def __init__(self, quick=False):

        self.quick = quick
        self.cache = {}
        self.history = []
        self.summary = []

        mode = "quick" if quick else "full"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.output = ROOT / "results" / f"{mode}_{timestamp}"
        self.output.mkdir(parents=True, exist_ok=True)

        _, self.val_loader = train_val_loaders(
            seed=GROUP_SEED,
            batch_size=128,
            split_seed=GROUP_SEED
        )

    def train_model(self, config, latent_dim, beta, seed):

        epochs = 1 if self.quick else config["epochs"]
        lr = config["learning_rate"]
        batch_size = config["batch_size"]

        key = (latent_dim, beta, seed, epochs, lr, batch_size)

        # Reuse identical runs across experiments.

        if key in self.cache:
            print("Reusing existing trained model:", key)
            return self.cache[key]

        run_name = (
            f"d{latent_dim}_beta{beta:g}"
            f"_seed{seed}_e{epochs}"
            f"_lr{lr:g}_bs{batch_size}"
        )

        folder = self.output / "models" / run_name
        folder.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 60)
        print("TRAINING:", run_name)
        print("=" * 60)

        start = time.perf_counter()

        record = {
            "run": run_name,
            "latent_dim": latent_dim,
            "beta": beta,
            "seed": seed,
            "split_seed": GROUP_SEED,
            "epochs": epochs,
            "learning_rate": lr,
            "batch_size": batch_size,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "elapsed_seconds": 0,
            "status": "",
            "error": ""
        }

        try:

            model = run_training(
                latent_dim=latent_dim,
                beta=beta,
                epochs=epochs,
                learning_rate=lr,
                batch_size=batch_size,
                seed=seed,
                output_dir=str(folder)
            )

            device = next(model.parameters()).device
            record["device"] = str(device)

            set_seed(GROUP_SEED)

            metrics = evaluate(
                model,
                self.val_loader,
                device=device,
                beta=beta
            )

            for name in (
                "reconstruction_loss",
                "kl_divergence",
                "negative_elbo",
                "total_loss"
            ):
                if not math.isfinite(metrics[name]):
                    raise ValueError(f"Non-finite metric: {name}")

            set_seed(GROUP_SEED)

            save_reconstructions(
                model,
                self.val_loader,
                folder / "reconstruction.png",
                device=device
            )

            save_prior_samples(
                model,
                latent_dim,
                folder / "prior_samples.png",
                device=device,
                seed=GROUP_SEED
            )

            result = {
                "model": model,
                "folder": folder,
                "metrics": metrics,
                "record": record,
                "device": device
            }

            with (folder / "metrics.json").open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(metrics, file, indent=4)

            record["status"] = "success"
            self.cache[key] = result

            return result

        except Exception as error:

            record["status"] = "failed"
            record["error"] = str(error)

            raise

        finally:

            record["elapsed_seconds"] = (
                time.perf_counter() - start
            )

            self.history.append(record)

            write_csv(
                self.output / "run_history.csv",
                self.history
            )

    def add_result(self, experiment, variant, run):

        folder = self.output / experiment
        folder.mkdir(parents=True, exist_ok=True)

        metrics = run["metrics"]
        record = run["record"]

        row = {
            "experiment": experiment,
            "variant": variant,
            "run": record["run"],
            "latent_dim": record["latent_dim"],
            "beta": record["beta"],
            "seed": record["seed"],
            "epochs": record["epochs"],
            "reconstruction_loss": metrics["reconstruction_loss"],
            "kl_divergence": metrics["kl_divergence"],
            "negative_elbo": metrics["negative_elbo"],
            "total_loss": metrics["total_loss"],
            "kl_per_dimension": json.dumps(
                metrics["kl_per_dimension"]
            )
        }

        self.summary.append(row)

        copy2(
            run["folder"] / "reconstruction.png",
            folder / f"{variant}_reconstruction.png"
        )

        copy2(
            run["folder"] / "prior_samples.png",
            folder / f"{variant}_prior_samples.png"
        )

        write_csv(
            folder / "metrics.csv",
            [
                row for row in self.summary
                if row["experiment"] == experiment
            ]
        )

        write_csv(
            self.output / "summary.csv",
            self.summary
        )

    # ==========================================
    # EXPERIMENT A: BETA SWEEP
    # ==========================================

    def experiment_a(self):

        config = load_config("A")

        for beta in config["beta_values"]:

            run = self.train_model(
                config,
                config["latent_dim"],
                beta,
                config["seed"]
            )

            self.add_result(
                "A",
                f"beta_{beta:g}",
                run
            )

    # ==========================================
    # EXPERIMENT B: LATENT DIMENSION COMPARISON
    # ==========================================

    def experiment_b(self):

        config = load_config("B")

        for latent_dim in config["latent_dims"]:

            run = self.train_model(
                config,
                latent_dim,
                config["beta"],
                config["seed"]
            )

            self.add_result(
                "B",
                f"latent_{latent_dim}",
                run
            )

            if latent_dim == 2:

                means, labels = extract_posterior_means(
                    run["model"],
                    self.val_loader,
                    device=run["device"]
                )

                means = means.cpu().numpy()
                labels = labels.cpu().numpy()

                fig, ax = plt.subplots(figsize=(8, 6))

                scatter = ax.scatter(
                    means[:, 0],
                    means[:, 1],
                    c=labels,
                    cmap="tab10",
                    vmin=-0.5,
                    vmax=9.5,
                    s=8,
                    alpha=0.65
                )

                fig.colorbar(
                    scatter,
                    ax=ax,
                    ticks=range(10),
                    label="Fashion-MNIST class"
                )

                ax.set_xlabel("Latent dimension 1")
                ax.set_ylabel("Latent dimension 2")
                ax.set_title("Validation posterior means")

                fig.tight_layout()

                fig.savefig(
                    self.output / "B" / "latent_scatter.png",
                    dpi=200
                )

                plt.close(fig)

    # ==========================================
    # EXPERIMENT C: TRAVERSAL AND INTERPOLATION
    # ==========================================

    def experiment_c(self):

        config = load_config("C")

        run = self.train_model(
            config,
            config["latent_dim"],
            config["beta"],
            config["seed"]
        )

        self.add_result("C", "latent_model", run)

        model = run["model"]
        device = run["device"]

        means, labels = extract_posterior_means(
            model,
            self.val_loader,
            device=device
        )

        means = means.to(device)

        model.eval()

        steps = config["traversal_steps"]

        values = torch.linspace(
            config["traversal_min"],
            config["traversal_max"],
            steps,
            device=device
        )

        rows = []

        with torch.no_grad():

            # Fix other coordinates at posterior mean.

            for dimension in config["traversal_dimensions"]:

                z = means[0].repeat(steps, 1)
                z[:, dimension] = values

                logits = model.decoder(z)

                images = torch.sigmoid(logits).reshape(
                    -1, 1, 28, 28
                )

                rows.append(images.cpu())

            traversal = torch.cat(rows)

            save_image(
                traversal,
                self.output / "C" / "latent_traversal.png",
                nrow=steps
            )

            # Pick two images from different classes.

            first = 0

            second = int(
                torch.where(labels != labels[first])[0][0].item()
            )

            z1 = means[first]
            z2 = means[second]

            weights = torch.linspace(
                0, 1, steps, device=device
            ).unsqueeze(1)

            interpolated = (
                (1 - weights) * z1 + weights * z2
            )

            logits = model.decoder(interpolated)

            images = torch.sigmoid(logits).reshape(
                -1, 1, 28, 28
            )

            save_image(
                images.cpu(),
                self.output / "C" / "interpolation.png",
                nrow=steps
            )

            original1 = self.val_loader.dataset[first][0]
            original2 = self.val_loader.dataset[second][0]

            save_image(
                torch.stack([original1, original2]),
                self.output / "C" / "interpolation_endpoints.png",
                nrow=2
            )

        with (
            self.output / "C" / "traversal_details.json"
        ).open("w", encoding="utf-8") as file:

            json.dump(
                {
                    "dimensions": config["traversal_dimensions"],
                    "coordinate_values": values.cpu().tolist(),
                    "fixed_coordinates": means[0].cpu().tolist(),
                    "interpolation_classes": [
                        int(labels[first].item()),
                        int(labels[second].item())
                    ]
                },
                file,
                indent=4
            )

    # ==========================================
    # EXPERIMENT D: POSTERIOR COLLAPSE
    # ==========================================

    def experiment_d(self):

        config = load_config("D")

        normal = self.train_model(
            config,
            config["latent_dim"],
            1.0,
            config["seed"]
        )

        high_beta = self.train_model(
            config,
            config["latent_dim"],
            config["beta"],
            config["seed"]
        )

        self.add_result("D", "normal", normal)
        self.add_result("D", "high_beta", high_beta)

        normal_kl = normal["metrics"]["kl_per_dimension"]
        high_beta_kl = high_beta["metrics"]["kl_per_dimension"]

        positions = np.arange(len(normal_kl))
        width = 0.35

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.bar(
            positions - width / 2,
            normal_kl,
            width,
            label="Beta = 1"
        )

        ax.bar(
            positions + width / 2,
            high_beta_kl,
            width,
            label=f"Beta = {config['beta']:g}"
        )

        ax.set_xticks(
            positions,
            [str(i + 1) for i in positions]
        )

        ax.set_xlabel("Latent dimension")
        ax.set_ylabel("KL divergence (nats/image)")
        ax.set_title("Normal versus high-beta model")
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            self.output / "D" / "kl_comparison.png",
            dpi=200
        )

        plt.close(fig)

    # ==========================================
    # EXPERIMENT E: KL-OFF
    # ==========================================

    def experiment_e(self):

        config = load_config("E")

        run = self.train_model(
            config,
            config["latent_dim"],
            config["beta"],
            config["seed"]
        )

        self.add_result("E", "beta_0", run)

    # ==========================================
    # EXPERIMENT F: SEED COMPARISON
    # ==========================================

    def experiment_f(self):

        config = load_config("F")

        for seed in config["seeds"]:

            run = self.train_model(
                config,
                config["latent_dim"],
                config["beta"],
                seed
            )

            self.add_result(
                "F",
                f"seed_{seed}",
                run
            )

    def run_all(self):

        start = time.perf_counter()

        self.experiment_a()
        self.experiment_b()
        self.experiment_c()
        self.experiment_d()
        self.experiment_e()
        self.experiment_f()

        elapsed = time.perf_counter() - start

        print("\n" + "=" * 60)
        print("ALL EXPERIMENTS COMPLETED")
        print("=" * 60)

        print(f"Total elapsed time: {elapsed:.2f} seconds")
        print("Results:", self.output)
        print("Summary:", self.output / "summary.csv")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run all experiments with one epoch per model."
    )

    args = parser.parse_args()

    runner = ExperimentRunner(quick=args.quick)
    runner.run_all()