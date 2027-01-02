
import argparse
import json
from pathlib import Path

from src.train import run_training


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path):
    config_path = Path(config_path)

    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def run_model(config, output_name, latent_dim, beta, seed):
    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / config["experiment"]
        / output_name
    )

    print("\n" + "=" * 60)
    print(f"Running experiment {config['experiment']}: {output_name}")
    print("=" * 60)

    run_training(
        latent_dim=latent_dim,
        beta=beta,
        epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        batch_size=config["batch_size"],
        seed=seed,
        output_dir=str(output_dir)
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run VAE experiments using JSON configurations."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the experiment JSON configuration."
    )

    args = parser.parse_args()
    config = load_config(args.config)

    experiment = config["experiment"]

    # Experiment A: Beta sweep
    if experiment == "A":
        for beta in config["beta_values"]:
            run_model(
                config,
                output_name=f"beta_{beta}",
                latent_dim=config["latent_dim"],
                beta=beta,
                seed=config["seed"]
            )

    # Experiment B: Latent dimension comparison
    elif experiment == "B":
        for latent_dim in config["latent_dims"]:
            run_model(
                config,
                output_name=f"latent_{latent_dim}",
                latent_dim=latent_dim,
                beta=config["beta"],
                seed=config["seed"]
            )

    # Experiment F: Seed comparison
    elif experiment == "F":
        for seed in config["seeds"]:
            run_model(
                config,
                output_name=f"seed_{seed}",
                latent_dim=config["latent_dim"],
                beta=config["beta"],
                seed=seed
            )

    # Experiments C, D and E: Single model runs
    else:
        run_model(
            config,
            output_name=f"latent_{config['latent_dim']}_beta_{config['beta']}",
            latent_dim=config["latent_dim"],
            beta=config["beta"],
            seed=config["seed"]
        )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
