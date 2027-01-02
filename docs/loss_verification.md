# Mathematical Verification of VAE Loss Implementation

## 1. Objective and scope

Verify that `src/loss.py` implements the mathematical objective derived in `docs/elbo_derivation.md` and summarized in `report/sections/elbo_derivation.tex`. Review all six functions, their reductions, numerical behavior and gradients. This document is a verification worksheet, not a claim that independent verification has already been completed.

## 2. Mathematical reference and code review

Let B be the batch size, D the latent dimension, P=784 the number of Fashion-MNIST pixels, a the decoder logits, x the input pixels in [0,1], and v = log(sigma²). The prior is standard normal and the approximate posterior is diagonal Gaussian.

### 2.1 Reconstruction loss — `reconstruction_loss`

$$
R=-\frac{1}{B}\sum_{b=1}^{B}\sum_{i=1}^{P}[x_{bi}\log\sigma(a_{bi})+(1-x_{bi})\log(1-\sigma(a_{bi}))].
$$

Expected implementation: `binary_cross_entropy_with_logits` with `reduction="none"`, flatten non-batch dimensions, sum pixels, then average images. Decoder must supply raw logits, not sigmoid probabilities. For fractional grayscale targets this is a soft-target BCE objective; a literal Bernoulli observation model assumes binary observations. Check preprocessing and report this modeling distinction.

**Reviewer findings:** Matches section 6.3. The decoder gives raw logits; the loss sums over 784 pixels, then averages over the batch. Grayscale pixels are soft targets, so this is not an exact likelihood (section 6.4).

### 2.2 Gaussian KL — `kl_divergence`

$$
K=\frac{1}{2B}\sum_{b=1}^{B}\sum_{j=1}^{D}(\mu_{bj}^2+e^{v_{bj}}-1-v_{bj}).
$$

Check sign, squared mean, exponentiation of log variance, latent summation and batch averaging. KL should be nonnegative up to floating-point tolerance.

**Reviewer findings:** Matches section 7.5 in sign and all four terms. Sums over latent dimensions, then averages over the batch.

### 2.3 Negative ELBO — `negative_elbo`

$$
\mathrm{ELBO}=\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]-D_{KL}(q_\phi(z|x)\|p(z)),\qquad L=-\mathrm{ELBO}\approx R+K.
$$

The reconstruction term uses sampled decoder output as a Monte Carlo estimate. Verify that the function returns reconstruction plus KL, not their difference.

**Reviewer findings:** Pending.

### 2.4 Beta-VAE — `beta_vae_loss`

$$L_\beta=R+\beta K.$$

Check that beta weights only KL, beta=1 matches negative ELBO, and beta=0 returns reconstruction alone for finite inputs. Beta values 1, 2 and 8 are planned experiments. For beta other than 1 this is a modified objective, not the standard negative ELBO.

**Reviewer findings:** Pending.

### 2.5 Per-dimension KL — `kl_per_dimension`

$$k_j=\frac{1}{2B}\sum_{b=1}^{B}(\mu_{bj}^2+e^{v_{bj}}-1-v_{bj}),\qquad \sum_{j=1}^{D}k_j=K.$$

Expected output shape: `(D,)`. Check averaging over batch only. Near-zero KL dimensions may indicate inactive latent dimensions; interpret alongside reconstruction and other diagnostics.

**Reviewer findings:** Pending.

### 2.6 Loss component tracking — `loss_components`

Expected dictionary keys: `total_loss`, `reconstruction_loss`, `kl_divergence`, `weighted_kl`, `kl_per_dimension`. Verify total = reconstruction + weighted KL, weighted KL = beta × KL, and per-dimension KL sums to unweighted KL. Total loss must retain its computation graph for backpropagation. Detach metrics when logging in the training loop.

**Reviewer findings:** Pending.

## 3. Reproducible sanity checks

Run from the repository root using the project Python environment. Inspect `src/loss.py` first. The following is a small reference test snippet; the reviewer should independently check its assumptions and record actual outputs. Missing functions should be recorded as pending implementation, not passed.

```python
import math
import torch
from src.loss import (reconstruction_loss, kl_divergence, negative_elbo,
                      beta_vae_loss, kl_per_dimension, loss_components)

x = torch.zeros(2, 1, 28, 28)
a = torch.zeros_like(x)
mu = torch.ones(2, 8)
v = torch.zeros_like(mu)
R = reconstruction_loss(a, x)
K = kl_divergence(mu, v)
print('Reconstruction:', R.item())
print('Zero KL:', kl_divergence(torch.zeros_like(mu), v).item())
print('Nonzero KL:', K.item())
print('Negative ELBO:', negative_elbo(a, x, mu, v).item())
for beta in (0, 1, 2, 8):
    print('Beta', beta, beta_vae_loss(a, x, mu, v, beta=beta).item())
print('Per-dimension KL:', kl_per_dimension(mu, v))
print('Per-dimension sum:', kl_per_dimension(mu, v).sum().item())
print('Components:', loss_components(a, x, mu, v, beta=2))
```

Use an absolute tolerance of 0.0001 for the scalar reference values below (float32). The expected reconstruction is 784 × ln(2); KL is 8 × 0.5.

| Test | Expected | Maliha's reported result | Labiba actual | Status |
|---|---|---|---|---|
| Reconstruction | 543.42749 | 543.42749 | Pending | Pending |
| Zero KL | 0 | 0.0 | Pending | Pending |
| Nonzero KL | 4 | 4.0 | Pending | Pending |
| Negative ELBO | 547.42749 | 547.427490234375 | Pending | Pending |
| Beta=0 | 543.42749 | Not supplied | Pending | Pending |
| Beta=1 | 547.42749 | Not supplied | Pending | Pending |
| Beta=2 | 551.42749 | Not supplied | Pending | Pending |
| Beta=8 | 575.42749 | Not supplied | Pending | Pending |
| Per-dimension KL | Eight values of 0.5 | Eight values of 0.5 | Pending | Pending |
| Per-dimension sum | 4 | 4.0 | Pending | Pending |
| Component consistency | All identities hold | Not supplied | Pending | Pending |

## 4. Additional independent checks

| Check | Procedure | Actual / status |
|---|---|---|
| Batch reduction | Duplicate the same batch and verify scalar losses are unchanged; also test unequal samples | Pending |
| Latent shapes | Repeat with D=2 and D=8; verify per-dimension shape | Pending |
| Nonzero log variance | Compare KL for mu=0 and v=ln(2) against D × (1-ln(2))/2 | Pending |
| Gradient flow | Use logits, mu and logvar with requires_grad=True; call backward on total loss and check gradients exist and are finite | Pending |
| Numerical stability | Test logits ±100 and moderate log variances (e.g. ±10); verify finite loss and gradients | Pending |
| Training interface | Check actual model outputs, input scaling, shapes and training loss call when available | Pending |

For extreme positive log variance, exponentiation may overflow in finite precision. Do not claim unconditional numerical stability or silently change the mathematical objective.

## 5. Issues and recommendations

| Issue | Function / evidence | Expected behavior | Observed behavior | Recommendation |
|---|---|---|---|---|
| Pending review | — | — | — | — |

## 6. Conclusion

Complete after independent review. State which tests passed, failed or remain pending; identify the reviewed commit and any unresolved mathematical or integration issues. Do not infer successful model training from synthetic loss checks.


