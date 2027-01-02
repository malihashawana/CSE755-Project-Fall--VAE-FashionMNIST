
import math

import pytest
import torch

from src.loss import (
    reconstruction_loss,
    kl_divergence,
    negative_elbo,
    elbo,
    beta_vae_loss,
    kl_per_dimension,
    loss_components,
)


@pytest.fixture
def sample_inputs():
    x = torch.zeros(2, 1, 28, 28)
    logits = torch.zeros_like(x)
    mu = torch.ones(2, 8)
    logvar = torch.zeros(2, 8)

    return logits, x, mu, logvar


# 1. Reconstruction loss
def test_reconstruction_loss(sample_inputs):
    logits, x, _, _ = sample_inputs

    actual = reconstruction_loss(logits, x)
    expected = 784 * math.log(2)

    assert actual.item() == pytest.approx(expected, rel=1e-6)


# 2. Perfect reconstruction
def test_near_perfect_reconstruction():
    x = torch.zeros(2, 1, 28, 28)
    logits = torch.full_like(x, -20.0)

    loss = reconstruction_loss(logits, x)

    assert loss.item() < 1e-4


# 3. Zero KL divergence
@pytest.mark.parametrize("latent_dim", [2, 8])
def test_zero_kl_divergence(latent_dim):
    mu = torch.zeros(2, latent_dim)
    logvar = torch.zeros(2, latent_dim)

    assert kl_divergence(mu, logvar).item() == 0.0
    assert torch.all(kl_per_dimension(mu, logvar) == 0.0)


# 4. Non-zero KL divergence
def test_nonzero_kl_divergence(sample_inputs):
    _, _, mu, logvar = sample_inputs

    actual = kl_divergence(mu, logvar)

    assert actual.item() == pytest.approx(4.0)


# 5. KL with non-zero log variance
def test_kl_with_nonzero_logvar():
    mu = torch.zeros(2, 8)
    logvar = torch.full((2, 8), math.log(2))

    actual = kl_divergence(mu, logvar)
    expected = 4 * (1 - math.log(2))

    assert actual.item() == pytest.approx(expected, rel=1e-6)


# 6. Negative ELBO
def test_negative_elbo(sample_inputs):
    logits, x, mu, logvar = sample_inputs

    actual = negative_elbo(logits, x, mu, logvar)
    expected = 784 * math.log(2) + 4

    assert actual.item() == pytest.approx(expected, rel=1e-6)


# 7. ELBO and negative ELBO consistency
def test_elbo_sign_consistency(sample_inputs):
    logits, x, mu, logvar = sample_inputs

    positive = elbo(logits, x, mu, logvar)
    negative = negative_elbo(logits, x, mu, logvar)

    torch.testing.assert_close(positive, -negative)


# 8. Beta-VAE objective
@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0, 8.0])
def test_beta_vae_loss(sample_inputs, beta):
    logits, x, mu, logvar = sample_inputs

    actual = beta_vae_loss(
        logits, x, mu, logvar, beta=beta
    )

    expected = 784 * math.log(2) + beta * 4

    assert actual.item() == pytest.approx(expected, rel=1e-6)


# 9. Beta = 1 equals standard negative ELBO
def test_beta_one_equals_negative_elbo(sample_inputs):
    logits, x, mu, logvar = sample_inputs

    beta_loss = beta_vae_loss(
        logits, x, mu, logvar, beta=1.0
    )

    standard_loss = negative_elbo(
        logits, x, mu, logvar
    )

    torch.testing.assert_close(beta_loss, standard_loss)


# 10. Per-dimension KL
def test_kl_per_dimension(sample_inputs):
    _, _, mu, logvar = sample_inputs

    actual = kl_per_dimension(mu, logvar)
    expected = torch.full((8,), 0.5)

    torch.testing.assert_close(actual, expected)


# 11. Per-dimension KL consistency
def test_per_dimension_kl_sum(sample_inputs):
    _, _, mu, logvar = sample_inputs

    per_dim = kl_per_dimension(mu, logvar)
    total = kl_divergence(mu, logvar)

    torch.testing.assert_close(per_dim.sum(), total)


# 12. Batch reduction
def test_batch_reduction():
    x = torch.zeros(2, 1, 28, 28)
    logits = torch.zeros_like(x)
    logits[1] = 1.0

    mu = torch.zeros(2, 8)
    mu[1] = 2.0
    logvar = torch.zeros_like(mu)

    batch_recon = reconstruction_loss(logits, x)

    expected_recon = 784 * (
        math.log(2) + math.log1p(math.exp(1))
    ) / 2

    assert batch_recon.item() == pytest.approx(
        expected_recon, rel=1e-6
    )

    batch_kl = kl_divergence(mu, logvar)

    assert batch_kl.item() == pytest.approx(8.0)


# 13. Loss component consistency
def test_loss_components(sample_inputs):
    logits, x, mu, logvar = sample_inputs
    beta = 2.0

    result = loss_components(
        logits, x, mu, logvar, beta=beta
    )

    recon = result["reconstruction_loss"]
    kl = result["kl_divergence"]

    torch.testing.assert_close(
        result["total_loss"], recon + beta * kl
    )

    torch.testing.assert_close(
        result["weighted_kl"], beta * kl
    )

    torch.testing.assert_close(
        result["negative_elbo"], recon + kl
    )

    torch.testing.assert_close(
        result["elbo"], -(recon + kl)
    )

    torch.testing.assert_close(
        result["kl_per_dimension"].sum(), kl
    )


# 14. Gradient flow
def test_gradient_flow():
    x = torch.zeros(2, 1, 28, 28)

    logits = torch.zeros_like(
        x, requires_grad=True
    )

    mu = torch.ones(2, 8, requires_grad=True)

    logvar = torch.full(
        (2, 8), 0.5, requires_grad=True
    )

    loss = beta_vae_loss(
        logits, x, mu, logvar, beta=2.0
    )

    loss.backward()

    for tensor in [logits, mu, logvar]:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert torch.count_nonzero(tensor.grad) > 0


# 15. Numerical stability
@pytest.mark.parametrize("value", [-20.0, 20.0])
def test_numerical_stability(value):
    x = torch.zeros(2, 1, 28, 28)
    logits = torch.full_like(x, value)

    mu = torch.ones(2, 8)
    logvar = torch.full((2, 8), value)

    loss = beta_vae_loss(
        logits, x, mu, logvar, beta=8.0
    )

    assert torch.isfinite(loss).item()
    assert loss.item() >= 0


# 16. Different latent dimensions
@pytest.mark.parametrize("latent_dim", [2, 8])
def test_latent_dimensions(latent_dim):
    mu = torch.ones(2, latent_dim)
    logvar = torch.zeros_like(mu)

    per_dim = kl_per_dimension(mu, logvar)
    total_kl = kl_divergence(mu, logvar)

    assert per_dim.shape == (latent_dim,)

    assert total_kl.item() == pytest.approx(
        latent_dim * 0.5
    )

    torch.testing.assert_close(
        per_dim.sum(), total_kl
    )
