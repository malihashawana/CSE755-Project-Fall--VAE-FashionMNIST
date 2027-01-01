import pytest
import torch

from src.model import VAE, Encoder, Decoder, reparameterize
from src.loss import loss_components


@pytest.mark.parametrize("latent_dim", [2, 8])
def test_encoder_decoder_shapes(latent_dim):
    x = torch.rand(4, 1, 28, 28)
    mu, logvar = Encoder(latent_dim)(x)
    assert mu.shape == (4, latent_dim)
    assert logvar.shape == (4, latent_dim)

    logits = Decoder(latent_dim)(torch.randn(4, latent_dim))
    assert logits.shape == (4, 1, 28, 28)


@pytest.mark.parametrize("latent_dim", [2, 8])
def test_reparameterize_shape(latent_dim):
    mu = torch.zeros(4, latent_dim)
    logvar = torch.zeros(4, latent_dim)
    assert reparameterize(mu, logvar).shape == (4, latent_dim)


def test_reparameterize_zero_variance_returns_mu():
    mu = torch.randn(4, 2)
    logvar = torch.full((4, 2), -50.0)  # sigma ~ 0
    torch.testing.assert_close(reparameterize(mu, logvar), mu, atol=1e-6, rtol=0)


@pytest.mark.parametrize("latent_dim", [2, 8])
def test_vae_forward_and_loss_shapes(latent_dim):
    x = torch.rand(4, 1, 28, 28)
    model = VAE(latent_dim)
    logits, mu, logvar = model(x)

    assert logits.shape == x.shape
    assert mu.shape == (4, latent_dim)
    assert logvar.shape == (4, latent_dim)

    out = loss_components(logits, x, mu, logvar, beta=1.0)
    assert out["total_loss"].dim() == 0
    assert out["reconstruction_loss"].dim() == 0
    assert out["kl_divergence"].dim() == 0
    assert out["kl_per_dimension"].shape == (latent_dim,)


@pytest.mark.parametrize("latent_dim", [2, 8])
def test_backward_gives_gradients(latent_dim):
    x = torch.rand(4, 1, 28, 28)
    model = VAE(latent_dim)
    logits, mu, logvar = model(x)
    out = loss_components(logits, x, mu, logvar, beta=2.0)
    out["total_loss"].backward()

    assert model.encoder.mu.weight.grad is not None
    assert model.encoder.logvar.weight.grad is not None
    assert model.decoder.net[0].weight.grad is not None


def test_sample_shape():
    assert VAE(8).sample(5).shape == (5, 1, 28, 28)