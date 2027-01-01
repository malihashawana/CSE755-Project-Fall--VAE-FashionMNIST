
from pathlib import Path
from contextlib import contextmanager

import torch
from torchvision.utils import save_image

from src.loss import loss_components


@contextmanager
def evaluation_mode(model):
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)


def reshape_logits(logits, images):
    if logits.shape == images.shape:
        return logits

    expected_pixels = images[0].numel()

    if (
        logits.ndim == 2
        and logits.shape[0] == images.shape[0]
        and logits.shape[1] == expected_pixels
    ):
        return logits.reshape_as(images)

    raise ValueError(
        "Decoder output shape is incompatible "
        "with input image shape."
    )


# 1. Dataset-level evaluation metrics
def evaluate(model, loader, device="cpu", beta=1.0):

    totals = {
        "total_loss": 0.0,
        "reconstruction_loss": 0.0,
        "kl_divergence": 0.0,
        "weighted_kl": 0.0,
        "negative_elbo": 0.0,
        "elbo": 0.0,
    }

    total_kl_per_dim = None
    total_images = 0

    with evaluation_mode(model):

        for images, _ in loader:

            images = images.to(device)
            batch_size = images.size(0)

            recon_logits, mu, logvar = model(images)

            recon_logits = reshape_logits(
                recon_logits, images
            )

            components = loss_components(
                recon_logits,
                images,
                mu,
                logvar,
                beta=beta,
            )

            for key in totals:
                totals[key] += (
                    components[key].item() * batch_size
                )

            batch_kl = (
                components["kl_per_dimension"]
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
        raise ValueError("Evaluation loader is empty.")

    metrics = {
        key: value / total_images
        for key, value in totals.items()
    }

    metrics["kl_per_dimension"] = (
        total_kl_per_dim / total_images
    ).tolist()

    metrics["num_images"] = total_images

    return metrics


# 2. Original vs reconstructed images
def save_reconstructions(
    model,
    loader,
    output_path,
    device="cpu",
    num_images=10,
):

    with evaluation_mode(model):

        images, _ = next(iter(loader))

        images = images[:num_images].to(device)

        recon_logits, _, _ = model(images)

        recon_logits = reshape_logits(
            recon_logits, images
        )

        reconstructions = torch.sigmoid(
            recon_logits
        )

        comparison = torch.cat(
            [images, reconstructions],
            dim=0,
        )

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_image(
            comparison.cpu(),
            str(output_path),
            nrow=images.size(0),
        )

    return output_path


# 3. Generate images from standard normal prior
def save_prior_samples(
    model,
    latent_dim,
    output_path,
    device="cpu",
    num_samples=64,
    image_size=28,
    seed=1002,
):

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    with evaluation_mode(model):

        z = torch.randn(
            num_samples,
            latent_dim,
            generator=generator,
        ).to(device)

        logits = model.decoder(z)

        generated_images = torch.sigmoid(logits)

        generated_images = generated_images.reshape(
            num_samples,
            1,
            image_size,
            image_size,
        )

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_image(
            generated_images.cpu(),
            str(output_path),
            nrow=8,
        )

    return output_path


# 4. Extract posterior means for latent visualization
def extract_posterior_means(
    model,
    loader,
    device="cpu",
):

    posterior_means = []
    class_labels = []

    with evaluation_mode(model):

        for images, labels in loader:

            images = images.to(device)

            _, mu, _ = model(images)

            posterior_means.append(mu.cpu())
            class_labels.append(labels.cpu())

    if not posterior_means:
        raise ValueError("Evaluation loader is empty.")

    return (
        torch.cat(posterior_means, dim=0),
        torch.cat(class_labels, dim=0),
    )


# 5. Print evaluation summary
def print_evaluation_metrics(metrics):

    print("\nEvaluation Results")
    print("-" * 40)

    print(
        f"Total images: "
        f"{metrics['num_images']}"
    )

    for key in [
        "total_loss",
        "reconstruction_loss",
        "kl_divergence",
        "weighted_kl",
        "negative_elbo",
        "elbo",
    ]:
        print(
            f"{key}: {metrics[key]:.6f}"
        )

    print("\nKL per latent dimension:")

    for index, value in enumerate(
        metrics["kl_per_dimension"],
        start=1,
    ):
        print(
            f"Dimension {index}: {value:.6f}"
        )
