import torch
import torch.nn.functional as F


def reconstruction_loss(recon_logits, x):
    pixel_loss = F.binary_cross_entropy_with_logits(
        recon_logits, x, reduction="none"
    )

    image_loss = pixel_loss.flatten(start_dim=1).sum(dim=1)

    return image_loss.mean()

def kl_divergence(mu, logvar):
    kl_per_dim = -0.5 * (
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    kl_per_image = kl_per_dim.sum(dim=1)

    return kl_per_image.mean()

def negative_elbo(recon_logits, x, mu, logvar):
    recon = reconstruction_loss(recon_logits, x)
    kl = kl_divergence(mu, logvar)

    return recon + kl

def beta_vae_loss(recon_logits, x, mu, logvar, beta=1.0):
    recon = reconstruction_loss(recon_logits, x)
    kl = kl_divergence(mu, logvar)

    return recon + beta * kl


def kl_per_dimension(mu, logvar):
    kl_per_dim = -0.5 * (
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return kl_per_dim.mean(dim=0)


def loss_components(recon_logits, x, mu, logvar, beta=1.0):
    recon = reconstruction_loss(recon_logits, x)
    kl = kl_divergence(mu, logvar)
    per_dim_kl = kl_per_dimension(mu, logvar)

    neg_elbo = recon + kl
    elbo_value = -neg_elbo
    total_loss = recon + beta * kl

    return {
        "total_loss": total_loss,
        "elbo": elbo_value,
        "negative_elbo": neg_elbo,
        "reconstruction_loss": recon,
        "kl_divergence": kl,
        "weighted_kl": beta * kl,
        "kl_per_dimension": per_dim_kl
    }


def elbo(recon_logits, x, mu, logvar):
    return -negative_elbo(recon_logits, x, mu, logvar)