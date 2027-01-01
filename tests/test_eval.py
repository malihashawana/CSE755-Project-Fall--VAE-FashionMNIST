
import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.eval import (
    evaluate,
    save_reconstructions,
    save_prior_samples,
    extract_posterior_means,
    evaluation_mode,
)


class DummyVAE(nn.Module):

    def __init__(self, latent_dim=8):
        super().__init__()
        self.latent_dim = latent_dim

    def forward(self, x):
        batch_size = x.size(0)

        recon_logits = torch.ones_like(x)

        mu = x[:, 0, 0, 0].reshape(
            batch_size, 1
        ).repeat(1, self.latent_dim)

        logvar = torch.zeros_like(mu)

        return recon_logits, mu, logvar

    def decode(self, z):
        return z[:, :1].expand(-1, 784)


class EvaluationTests(unittest.TestCase):

    def setUp(self):

        self.images = torch.zeros(3, 1, 28, 28)
        self.images[2] = 1.0

        self.labels = torch.tensor([0, 1, 2])

        self.dataset = TensorDataset(
            self.images,
            self.labels,
        )

        self.loader = DataLoader(
            self.dataset,
            batch_size=2,
            shuffle=False,
        )

        self.model = DummyVAE(latent_dim=8)

    # Test 1: Evaluation metrics
    def test_evaluation_metrics(self):

        metrics = evaluate(
            self.model,
            self.loader,
            device="cpu",
            beta=2.0,
        )

        expected_recon = 784 * (
            2 * math.log1p(math.exp(1))
            + math.log1p(math.exp(-1))
        ) / 3

        expected_kl = 4.0 / 3

        self.assertEqual(
            metrics["num_images"], 3
        )

        self.assertAlmostEqual(
            metrics["reconstruction_loss"],
            expected_recon,
            places=3,
        )

        self.assertAlmostEqual(
            metrics["kl_divergence"],
            expected_kl,
            places=5,
        )

        self.assertAlmostEqual(
            metrics["negative_elbo"],
            expected_recon + expected_kl,
            places=3,
        )

        self.assertAlmostEqual(
            metrics["elbo"],
            -(expected_recon + expected_kl),
            places=3,
        )

        self.assertAlmostEqual(
            metrics["total_loss"],
            expected_recon + 2 * expected_kl,
            places=3,
        )

    # Test 2: Per-dimension KL
    def test_per_dimension_kl(self):

        metrics = evaluate(
            self.model,
            self.loader,
        )

        per_dim = metrics["kl_per_dimension"]

        self.assertEqual(len(per_dim), 8)

        self.assertAlmostEqual(
            sum(per_dim),
            metrics["kl_divergence"],
            places=5,
        )

    # Test 3: Posterior means
    def test_posterior_extraction(self):

        means, labels = extract_posterior_means(
            self.model,
            self.loader,
        )

        self.assertEqual(
            tuple(means.shape), (3, 8)
        )

        torch.testing.assert_close(
            labels,
            self.labels,
        )

        torch.testing.assert_close(
            means[2],
            torch.ones(8),
        )

    # Test 4: Reconstruction image generation
    def test_reconstruction_grid(self):

        with tempfile.TemporaryDirectory() as folder:

            output = Path(folder) / "reconstruction.png"

            save_reconstructions(
                self.model,
                self.loader,
                output,
            )

            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)

    # Test 5: Prior sample generation
    def test_prior_samples(self):

        with tempfile.TemporaryDirectory() as folder:

            output = Path(folder) / "prior_samples.png"

            save_prior_samples(
                self.model,
                latent_dim=8,
                output_path=output,
                num_samples=16,
            )

            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)

    # Test 6: Evaluation mode restoration
    def test_evaluation_mode(self):

        self.model.train()

        with evaluation_mode(self.model):

            self.assertFalse(self.model.training)

            self.assertFalse(
                torch.is_grad_enabled()
            )

        self.assertTrue(self.model.training)


if __name__ == "__main__":
    unittest.main()
