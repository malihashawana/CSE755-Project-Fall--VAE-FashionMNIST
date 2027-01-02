"""T12: check src/loss.py and src/model.py against docs/elbo_derivation.md."""

import math

import pytest
import torch

from src.loss import beta_vae_loss
from src.model import VAE, reparameterize


def loss_by_hand(logits, x, mu, logvar, beta):
    """Batch objective from section 11, written with plain Python loops."""
    batch_size = len(x)
    total = 0.0

    for b in range(batch_size):
        # Section 6.3: sum the cross-entropy over the pixels of one image.
        recon = 0.0
        for a, pixel in zip(logits[b].flatten().tolist(), x[b].flatten().tolist()):
            prob = 1 / (1 + math.exp(-a))
            recon -= pixel * math.log(prob) + (1 - pixel) * math.log(1 - prob)

        # Section 7.5: sum the KL over the latent dimensions of one image.
        kl = 0.0
        for m, v in zip(mu[b].tolist(), logvar[b].tolist()):
            kl += 0.5 * (m**2 + math.exp(v) - 1 - v)

        total += recon + beta * kl

    return total / batch_size  # average over images: nats per image


@pytest.mark.parametrize("latent_dim", [2, 8])
@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0, 8.0])
def test_loss_matches_derivation(latent_dim, beta):
    torch.manual_seed(1002)
    x = torch.rand(3, 1, 28, 28, dtype=torch.double)
    logits = torch.randn_like(x)
    mu = torch.randn(3, latent_dim, dtype=torch.double)
    logvar = torch.randn_like(mu)

    actual = beta_vae_loss(logits, x, mu, logvar, beta=beta).item()

    assert actual == pytest.approx(loss_by_hand(logits, x, mu, logvar, beta))


def test_reparameterization_matches_derivation():
    mu = torch.randn(4, 2, requires_grad=True)
    logvar = torch.randn(4, 2, requires_grad=True)

    torch.manual_seed(1002)
    z = reparameterize(mu, logvar)
    torch.manual_seed(1002)
    eps = torch.randn(4, 2)  # the same noise that reparameterize drew

    # Section 8: z = mu + exp(v / 2) * eps
    sigma = torch.exp(logvar / 2)
    torch.testing.assert_close(z, mu + sigma * eps)

    # Section 8.2: dz/dmu = 1 and dz/dv = exp(v / 2) * eps / 2
    z.sum().backward()
    torch.testing.assert_close(mu.grad, torch.ones_like(mu))
    torch.testing.assert_close(logvar.grad, (0.5 * sigma * eps).detach())


def test_decoder_returns_logits():
    torch.manual_seed(1002)
    logits = VAE(8).decoder(torch.randn(4, 8))

    # A sigmoid output is never negative, so negative values show raw logits.
    assert logits.min() < 0
