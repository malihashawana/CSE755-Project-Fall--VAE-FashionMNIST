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

**Reviewer findings:** Returns reconstruction plus KL, as in section 10.

### 2.4 Beta-VAE — `beta_vae_loss`

$$L_\beta=R+\beta K.$$

Check that beta weights only KL, beta=1 matches negative ELBO, and beta=0 returns reconstruction alone for finite inputs. Beta values 1, 2 and 8 are planned experiments. For beta other than 1 this is a modified objective, not the standard negative ELBO.

**Reviewer findings:** Beta multiplies only the KL. Beta = 1 gives the negative ELBO and beta = 0 gives reconstruction only.

### 2.5 Per-dimension KL — `kl_per_dimension`

$$k_j=\frac{1}{2B}\sum_{b=1}^{B}(\mu_{bj}^2+e^{v_{bj}}-1-v_{bj}),\qquad \sum_{j=1}^{D}k_j=K.$$

Expected output shape: `(D,)`. Check averaging over batch only. Near-zero KL dimensions may indicate inactive latent dimensions; interpret alongside reconstruction and other diagnostics.

**Reviewer findings:** Averages over the batch only. Output shape is (D,) and the values sum to the total KL.

### 2.6 Loss component tracking — `loss_components`

Expected dictionary keys: `total_loss`, `reconstruction_loss`, `kl_divergence`, `weighted_kl`, `kl_per_dimension`, `elbo`, `negative_elbo`. Verify total = reconstruction + weighted KL, weighted KL = beta × KL, and per-dimension KL sums to unweighted KL. Total loss must retain its computation graph for backpropagation. Detach metrics when logging in the training loop.

**Reviewer findings:** All identities hold. The function also returns elbo and negative_elbo, which were missing from the list above.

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

Use a relative tolerance of 1e-6 for the scalar reference values below (float32). The expected reconstruction is 784 × ln(2); KL is 8 × 0.5.

| Test | Expected | Maliha's reported result | Ejaz actual | Status |
|---|---|---|---|---|
| Reconstruction | 543.42739 | 543.42749 | 543.42749 | Pass |
| Zero KL | 0 | 0.0 | 0.0 | Pass |
| Nonzero KL | 4 | 4.0 | 4.0 | Pass |
| Negative ELBO | 547.42739 | 547.427490234375 | 547.42749 | Pass |
| Beta=0 | 543.42739 | Not supplied | 543.42749 | Pass |
| Beta=1 | 547.42739 | Not supplied | 547.42749 | Pass |
| Beta=2 | 551.42739 | Not supplied | 551.42749 | Pass |
| Beta=8 | 575.42739 | Not supplied | 575.42749 | Pass |
| Per-dimension KL | Eight values of 0.5 | Eight values of 0.5 | Eight values of 0.5 | Pass |
| Per-dimension sum | 4 | 4.0 | 4.0 | Pass |
| Component consistency | All identities hold | Not supplied | All hold | Pass |

## 4. Additional independent checks

| Check | Procedure | Actual / status |
|---|---|---|
| Batch reduction | Duplicate the same batch and verify scalar losses are unchanged; also test unequal samples | Pass: 656.3679 before and after duplicating; unequal samples covered by test_batch_reduction |
| Latent shapes | Repeat with D=2 and D=8; verify per-dimension shape | Pass: shapes (2,) and (8,) |
| Nonzero log variance | Compare KL for mu=0 and v=ln(2) against D × (1-ln(2))/2 | Pass: 0.30685 for D=2, 1.22741 for D=8 |
| Gradient flow | Use logits, mu and logvar with requires_grad=True; call backward on total loss and check gradients exist and are finite | Pass: covered by test_gradient_flow |
| Numerical stability | Test logits ±100 and moderate log variances (e.g. ±10); verify finite loss and gradients | Pass: loss and gradients finite in all four combinations |
| Training interface | Check actual model outputs, input scaling, shapes and training loss call when available | Pending |

For extreme positive log variance, exponentiation may overflow in finite precision. Do not claim unconditional numerical stability or silently change the mathematical objective.

## 5. Issues and recommendations

| Issue | Function / evidence | Expected behavior | Observed behavior | Recommendation |
|---|---|---|---|---|
| Expected value | Section 3 table | 784 × ln 2 = 543.42739 | Table listed 543.42749, the float32 output | Corrected here |
| Missing keys | `loss_components` | All returned keys listed | `elbo` and `negative_elbo` were missing | Added here |
| Random evaluation | `VAE.forward` | Repeatable metrics | z is sampled in evaluation mode too | Set a fixed seed before evaluating |
| Beta reporting | `total_loss` | Negative ELBO in result tables | Differs from negative ELBO when beta is not 1 | Report `negative_elbo` |
| Report section | `report/sections/elbo_derivation.tex` | Derivation summary | Only headings so far | Fill in before submission |

## 6. Conclusion

Reviewed by Ejaz at commit 9049da1. The loss functions and reparameterization match the derivation in sign, beta weighting and units (nats per image). All checks in section 3 passed. In section 4, only the training interface is pending, because training code does not exist yet. These checks use synthetic inputs and do not show that training works. Claude Code assisted with this review.


