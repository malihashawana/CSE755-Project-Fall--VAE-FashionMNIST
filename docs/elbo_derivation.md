# Mathematical Derivation of the Evidence Lower Bound (ELBO)

## 1. Probabilistic Formulation of Variational Autoencoder

A Variational Autoencoder (VAE) is a probabilistic generative model that learns a continuous latent representation of observed data. Unlike a conventional autoencoder, a VAE learns a probability distribution over the latent space rather than mapping each input to a single deterministic latent vector.

Let:

- \(x\) denote an observed input image.
- \(z\) denote a continuous latent variable.
- \(\theta\) denote the decoder parameters.
- \(\phi\) denote the encoder parameters.

The joint probability distribution is defined as:

\[
p_\theta(x,z)=p_\theta(x\mid z)p(z)
\]

where:

- \(p(z)\) is the prior distribution over latent variables.
- \(p_\theta(x\mid z)\) is the conditional likelihood of generating the observation from the latent variable.

The latent prior is assumed to be a standard multivariate Gaussian distribution:

\[
p(z)=\mathcal{N}(0,I)
\]

The generative process is:

\[
z\sim p(z)
\]

\[
x\sim p_\theta(x\mid z)
\]

The objective is to learn the model parameters that maximize the likelihood of the observed data.

---

## 2. Marginal Likelihood

The marginal likelihood, also known as the evidence, is obtained by integrating the joint distribution over the latent space:

\[
p_\theta(x)=\int p_\theta(x,z)\,dz
\]

Substituting the joint distribution:

\[
p_\theta(x)=\int p_\theta(x\mid z)p(z)\,dz
\]

Taking the logarithm:

\[
\log p_\theta(x)
=
\log\int p_\theta(x\mid z)p(z)\,dz
\]

For a nonlinear neural-network decoder, this integral is generally analytically intractable.

Consequently, directly maximizing the marginal log-likelihood becomes computationally difficult.

To address this problem, variational inference introduces an approximate posterior distribution.

---

## 3. Variational Inference

According to Bayes' theorem, the true posterior distribution is:

\[
p_\theta(z\mid x)
=
\frac{p_\theta(x\mid z)p(z)}
{p_\theta(x)}
\]

Since the marginal likelihood is difficult to compute, evaluating the true posterior is also challenging.

Variational inference introduces a tractable approximate posterior:

\[
q_\phi(z\mid x)
\]

The encoder parameterizes this approximate posterior as a diagonal Gaussian distribution:

\[
q_\phi(z\mid x)
=
\mathcal{N}
\left(
\mu_\phi(x),
\operatorname{diag}(\sigma_\phi^2(x))
\right)
\]

The encoder predicts two vectors:

\[
\mu=\mu_\phi(x)
\]

\[
\text{logvar}=\log\sigma_\phi^2(x)
\]

The variance can be recovered as:

\[
\sigma^2=\exp(\text{logvar})
\]

The standard deviation is therefore:

\[
\sigma=\exp\left(\frac{\text{logvar}}{2}\right)
\]

This parameterization allows the encoder to represent the approximate posterior using its mean and log-variance.

---

## 4. Derivation of the Evidence Lower Bound (ELBO)

### 4.1 Introducing the Approximate Posterior

Starting from the marginal log-likelihood:

\[
\log p_\theta(x)
=
\log\int p_\theta(x,z)\,dz
\]

Multiplying and dividing the integrand by the approximate posterior:

\[
\log p_\theta(x)
=
\log\int
q_\phi(z\mid x)
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\,dz
\]

Using the definition of expectation:

\[
\log p_\theta(x)
=
\log
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\right]
\]

### 4.2 Applying Jensen's Inequality

The logarithm is a concave function.

Therefore, Jensen's inequality states that:

\[
\log\mathbb{E}[Y]
\geq
\mathbb{E}[\log Y]
\]

Applying Jensen's inequality:

\[
\log p_\theta(x)
\geq
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\right]
\]

The right-hand side defines the Evidence Lower Bound:

\[
\mathcal{L}_{ELBO}(x)
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\right]
\]

Thus:

\[
\boxed{
\log p_\theta(x)\geq\mathcal{L}_{ELBO}(x)
}
\]

### 4.3 Expanding the Joint Distribution

Recall that:

\[
p_\theta(x,z)=p_\theta(x\mid z)p(z)
\]

Substituting into the ELBO:

\[
\mathcal{L}_{ELBO}(x)
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{p_\theta(x\mid z)p(z)}
{q_\phi(z\mid x)}
\right]
\]

Using logarithm properties:

\[
\mathcal{L}_{ELBO}(x)
=
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
+
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log\frac{p(z)}{q_\phi(z\mid x)}
\right]
\]

The second term is the negative KL divergence:

\[
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log\frac{p(z)}{q_\phi(z\mid x)}
\right]
=
-D_{KL}
\left(
q_\phi(z\mid x)\|p(z)
\right)
\]

Therefore, the final ELBO expression is:

\[
\boxed{
\mathcal{L}_{ELBO}(x)
=
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
-
D_{KL}
\left(
q_\phi(z\mid x)\|p(z)
\right)
}
\]

The ELBO consists of two main components:

1. Expected reconstruction log-likelihood.
2. KL divergence between the approximate posterior and the latent prior.

The first term encourages accurate reconstruction, while the second regularizes the latent distribution.

---

## 5. Relationship Between ELBO and Marginal Likelihood

Consider the KL divergence between the approximate posterior and the true posterior:

\[
D_{KL}
\left(
q_\phi(z\mid x)\|p_\theta(z\mid x)
\right)
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{q_\phi(z\mid x)}
{p_\theta(z\mid x)}
\right]
\]

Using Bayes' theorem:

\[
p_\theta(z\mid x)
=
\frac{p_\theta(x,z)}
{p_\theta(x)}
\]

Substituting:

\[
D_{KL}
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{q_\phi(z\mid x)p_\theta(x)}
{p_\theta(x,z)}
\right]
\]

Expanding the logarithm:

\[
D_{KL}
=
\mathbb{E}_{q_\phi(z\mid x)}
[\log q_\phi(z\mid x)]
+
\log p_\theta(x)
-
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x,z)]
\]

Rearranging:

\[
\log p_\theta(x)
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\right]
+
D_{KL}
\left(
q_\phi(z\mid x)\|p_\theta(z\mid x)
\right)
\]

Since the expectation is the ELBO:

\[
\boxed{
\log p_\theta(x)
=
\mathcal{L}_{ELBO}(x)
+
D_{KL}
\left(
q_\phi(z\mid x)\|p_\theta(z\mid x)
\right)
}
\]

KL divergence is always non-negative:

\[
D_{KL}(q\|p)\geq0
\]

Therefore:

\[
\log p_\theta(x)\geq\mathcal{L}_{ELBO}(x)
\]

The lower bound becomes tight when the approximate posterior matches the true posterior:

\[
q_\phi(z\mid x)=p_\theta(z\mid x)
\]

almost everywhere.

---

## 6. Derivation of Reconstruction Loss

### 6.1 Fashion-MNIST Input Representation

Fashion-MNIST images have dimensions:

\[
28\times28=784
\]

The pixel intensities are normalized to the range:

\[
x_i\in[0,1]
\]

Let the decoder output raw logits:

\[
a=f_\theta(z)
\]

The reconstructed pixel probabilities are obtained using the sigmoid function:

\[
\hat{x}_i=\operatorname{sigmoid}(a_i)
\]

where:

\[
\operatorname{sigmoid}(a_i)
=
\frac{1}{1+\exp(-a_i)}
\]

### 6.2 Bernoulli Likelihood

Assuming conditional independence between pixels, the decoder likelihood is modeled using a product of Bernoulli distributions:

\[
p_\theta(x\mid z)
=
\prod_{i=1}^{784}
\hat{x}_i^{x_i}
(1-\hat{x}_i)^{1-x_i}
\]

Taking the logarithm converts the product into a summation:

\[
\log p_\theta(x\mid z)
=
\log
\prod_{i=1}^{784}
\hat{x}_i^{x_i}
(1-\hat{x}_i)^{1-x_i}
\]

Using the logarithm of a product:

\[
\log p_\theta(x\mid z)
=
\sum_{i=1}^{784}
\log
\left[
\hat{x}_i^{x_i}
(1-\hat{x}_i)^{1-x_i}
\right]
\]

Applying logarithm properties:

\[
\log p_\theta(x\mid z)
=
\sum_{i=1}^{784}
\left[
x_i\log\hat{x}_i
+
(1-x_i)\log(1-\hat{x}_i)
\right]
\]

The negative log-likelihood becomes:

\[
-\log p_\theta(x\mid z)
=
-\sum_{i=1}^{784}
\left[
x_i\log\hat{x}_i
+
(1-x_i)\log(1-\hat{x}_i)
\right]
\]

### 6.3 Binary Cross-Entropy

The resulting reconstruction objective is:

\[
\boxed{
\mathcal{L}_{recon}
=
-\sum_{i=1}^{784}
\left[
x_i\log\hat{x}_i
+
(1-x_i)\log(1-\hat{x}_i)
\right]
}
\]

This is the Binary Cross-Entropy (BCE) reconstruction objective.

For normalized grayscale Fashion-MNIST images, BCE is commonly used with pixel values in \([0,1]\) as soft targets. This is a practical reconstruction objective based on the Bernoulli likelihood formulation.

### 6.4 Numerically Stable BCE with Logits

Instead of explicitly applying sigmoid and calculating logarithms, PyTorch provides `binary_cross_entropy_with_logits()`.

For a logit \(a\) and target \(x\), the numerically stable BCE expression is:

\[
\ell(a,x)
=
\max(a,0)-ax+
\log(1+\exp(-|a|))
\]

This avoids numerical instability that may occur when probabilities become very close to zero or one.

### 6.5 Batch-Level Reconstruction Loss

For a batch of \(B\) images:

\[
\boxed{
\mathcal{L}_{recon}^{batch}
=
\frac{1}{B}
\sum_{b=1}^{B}
\sum_{i=1}^{784}
\ell(a_{b,i},x_{b,i})
}
\]

The loss is summed over all pixels within each image and averaged over the batch.

This is the reduction strategy used in the project implementation.

---

## 7. Closed-Form Derivation of Gaussian KL Divergence

The KL divergence measures how different the approximate posterior distribution is from the prior distribution.

Its general definition is:

\[
D_{KL}(q\|p)
=
\int q(z)\log\frac{q(z)}{p(z)}\,dz
\]

Equivalently:

\[
D_{KL}(q\|p)
=
\mathbb{E}_{q}
[\log q(z)-\log p(z)]
\]

For the VAE, the approximate posterior is:

\[
q_\phi(z\mid x)
=
\mathcal{N}
(\mu,\operatorname{diag}(\sigma^2))
\]

The prior is:

\[
p(z)=\mathcal{N}(0,I)
\]

### 7.1 Log-Density of the Approximate Posterior

For a single latent dimension:

\[
q(z_j)
=
\frac{1}{\sqrt{2\pi\sigma_j^2}}
\exp
\left(
-\frac{(z_j-\mu_j)^2}{2\sigma_j^2}
\right)
\]

Taking the logarithm:

\[
\log q(z_j)
=
-\frac{1}{2}\log(2\pi)
-\frac{1}{2}\log\sigma_j^2
-\frac{(z_j-\mu_j)^2}{2\sigma_j^2}
\]

### 7.2 Log-Density of the Prior

For a standard normal distribution:

\[
p(z_j)
=
\frac{1}{\sqrt{2\pi}}
\exp\left(-\frac{z_j^2}{2}\right)
\]

Taking the logarithm:

\[
\log p(z_j)
=
-\frac{1}{2}\log(2\pi)
-\frac{z_j^2}{2}
\]

### 7.3 Evaluating the KL Expectation

Substitute both log-densities into the KL definition:

\[
D_{KL}(q_j\|p_j)
=
\mathbb{E}_{q_j}
[\log q(z_j)-\log p(z_j)]
\]

Expanding:

\[
D_{KL}(q_j\|p_j)
=
\mathbb{E}_{q_j}
\left[
-\frac{1}{2}\log\sigma_j^2
-\frac{(z_j-\mu_j)^2}{2\sigma_j^2}
+\frac{z_j^2}{2}
\right]
\]

The common \(-\frac12\log(2\pi)\) terms cancel.

Using the Gaussian expectation identities:

\[
\mathbb{E}_q[z_j]=\mu_j
\]

\[
\mathbb{E}_q[(z_j-\mu_j)^2]=\sigma_j^2
\]

\[
\mathbb{E}_q[z_j^2]
=
\mu_j^2+\sigma_j^2
\]

Substituting:

\[
D_{KL}(q_j\|p_j)
=
-\frac{1}{2}\log\sigma_j^2
-\frac{1}{2\sigma_j^2}\sigma_j^2
+\frac{1}{2}(\mu_j^2+\sigma_j^2)
\]

Simplifying:

\[
D_{KL}(q_j\|p_j)
=
-\frac{1}{2}\log\sigma_j^2
-\frac{1}{2}
+\frac{1}{2}\mu_j^2
+\frac{1}{2}\sigma_j^2
\]

Therefore:

\[
\boxed{
D_{KL}(q_j\|p_j)
=
\frac{1}{2}
\left(
\mu_j^2+\sigma_j^2-1-\log\sigma_j^2
\right)
}
\]

### 7.4 Multidimensional KL Divergence

Because the approximate posterior has diagonal covariance and the prior has independent dimensions, the total KL divergence is the sum across all \(d\) latent dimensions:

\[
\boxed{
D_{KL}(q_\phi(z\mid x)\|p(z))
=
\frac{1}{2}
\sum_{j=1}^{d}
\left(
\mu_j^2+\sigma_j^2-1-\log\sigma_j^2
\right)
}
\]

### 7.5 Log-Variance Representation

The encoder predicts log variance:

\[
v_j=\log\sigma_j^2
\]

Therefore:

\[
\sigma_j^2=\exp(v_j)
\]

Substituting into the analytical KL expression:

\[
D_{KL}
=
\frac{1}{2}
\sum_{j=1}^{d}
\left(
\mu_j^2+\exp(v_j)-1-v_j
\right)
\]

Rearranging:

\[
\boxed{
D_{KL}
=
-\frac{1}{2}
\sum_{j=1}^{d}
\left(
1+v_j-\mu_j^2-\exp(v_j)
\right)
}
\]

This is the closed-form KL expression implemented in the project.

### 7.6 Batch-Level KL Divergence

For a batch of \(B\) observations:

\[
\boxed{
\mathcal{L}_{KL}^{batch}
=
-\frac{1}{2B}
\sum_{b=1}^{B}
\sum_{j=1}^{d}
\left(
1+v_{b,j}
-\mu_{b,j}^2
-\exp(v_{b,j})
\right)
}
\]

The KL contribution is first summed over latent dimensions for each observation and then averaged across the batch.

### 7.7 Per-Dimension KL Divergence

The KL contribution of latent dimension \(j\) for observation \(b\) is:

\[
KL_{b,j}
=
\frac{1}{2}
\left(
\mu_{b,j}^2+\exp(v_{b,j})
-1-v_{b,j}
\right)
\]

The mean KL contribution of dimension \(j\) across the batch is:

\[
\overline{KL}_j
=
\frac{1}{B}
\sum_{b=1}^{B}KL_{b,j}
\]

Therefore:

\[
\boxed{
\mathcal{L}_{KL}^{batch}
=
\sum_{j=1}^{d}\overline{KL}_j
}
\]

This allows the contribution of individual latent dimensions to be monitored.

### 7.8 Zero KL Condition

If the approximate posterior equals the standard normal prior:

\[
\mu_j=0
\]

\[
\sigma_j^2=1
\]

Then:

\[
v_j=\log 1=0
\]

Substituting:

\[
KL_j
=
\frac{1}{2}(0+1-1-0)
=0
\]

Consequently:

\[
\boxed{D_{KL}=0}
\]

This is an important mathematical sanity check for the implementation.

---

## 8. Reparameterization Trick

The approximate posterior is defined as:

\[
z\sim\mathcal{N}(\mu,\operatorname{diag}(\sigma^2))
\]

Direct sampling makes differentiation through the stochastic sampling operation difficult.

The reparameterization trick introduces an independent standard Gaussian noise variable:

\[
\epsilon\sim\mathcal{N}(0,I)
\]

The latent variable is then expressed as:

\[
\boxed{
z=\mu+\sigma\odot\epsilon
}
\]

where \(\odot\) denotes element-wise multiplication.

Since:

\[
v=\log\sigma^2
\]

the standard deviation is:

\[
\sigma=\exp\left(\frac{v}{2}\right)
\]

Therefore:

\[
\boxed{
z=\mu+\exp\left(\frac{v}{2}\right)\odot\epsilon
}
\]

### 8.1 Distribution Preservation

The expected value of the transformed variable is:

\[
\mathbb{E}[z]
=
\mathbb{E}[\mu+\sigma\odot\epsilon]
\]

Since \(\mu\) and \(\sigma\) are fixed with respect to the random noise and \(\mathbb{E}[\epsilon]=0\):

\[
\boxed{\mathbb{E}[z]=\mu}
\]

Its covariance is:

\[
\operatorname{Cov}(z)
=
\operatorname{diag}(\sigma^2)
\]

Thus, the transformed variable follows the required approximate posterior distribution.

### 8.2 Gradient Propagation

For an individual latent dimension:

\[
z_j=\mu_j+\exp\left(\frac{v_j}{2}\right)\epsilon_j
\]

The derivative with respect to the mean is:

\[
\boxed{
\frac{\partial z_j}{\partial\mu_j}=1
}
\]

The derivative with respect to the log variance is:

\[
\boxed{
\frac{\partial z_j}{\partial v_j}
=
\frac{1}{2}
\exp\left(\frac{v_j}{2}\right)\epsilon_j
}
\]

These derivatives allow gradients to propagate through the latent representation to the encoder parameters.

---

## 9. Monte Carlo Estimation of the ELBO

The reconstruction term contains an expectation:

\[
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
\]

This expectation can be approximated using \(K\) samples from the approximate posterior:

\[
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
\approx
\frac{1}{K}
\sum_{k=1}^{K}
\log p_\theta(x\mid z^{(k)})
\]

where:

\[
z^{(k)}
=
\mu+\sigma\odot\epsilon^{(k)}
\]

and:

\[
\epsilon^{(k)}\sim\mathcal{N}(0,I)
\]

For one latent sample per observation:

\[
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
\approx
\log p_\theta(x\mid z^{(1)})
\]

The Gaussian KL term is evaluated analytically and does not require Monte Carlo estimation.

---

## 10. Negative ELBO Objective

The VAE learning objective is to maximize:

\[
\max_{\theta,\phi}
\mathcal{L}_{ELBO}
\]

Since gradient-based optimizers minimize a loss, the negative ELBO is used:

\[
\mathcal{L}_{VAE}
=
-\mathcal{L}_{ELBO}
\]

Substituting the ELBO expression:

\[
\mathcal{L}_{VAE}
=
-\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
+
D_{KL}
\left(
q_\phi(z\mid x)\|p(z)
\right)
\]

Defining the reconstruction loss:

\[
\mathcal{L}_{recon}
=
-\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
\]

And the KL loss:

\[
\mathcal{L}_{KL}
=
D_{KL}
\left(
q_\phi(z\mid x)\|p(z)
\right)
\]

The final standard VAE objective becomes:

\[
\boxed{
\mathcal{L}_{VAE}
=
\mathcal{L}_{recon}
+
\mathcal{L}_{KL}
}
\]

For a batch of observations, using one latent sample per observation:

\[
\boxed{
\widehat{\mathcal{L}}_{VAE}^{batch}
=
\frac{1}{B}
\sum_{b=1}^{B}
\left[
\sum_{i=1}^{784}
\ell(a_{b,i},x_{b,i})
+
\frac{1}{2}
\sum_{j=1}^{d}
\left(
\mu_{b,j}^2+\exp(v_{b,j})
-1-v_{b,j}
\right)
\right]
}
\]

This matches the reduction convention used in the project's loss implementation: pixel losses are summed per image, KL contributions are summed per image, and the combined objective is averaged across the batch.

### Final ELBO and Negative ELBO Objectives

The final ELBO maximization objective is:

$$
\boxed{
\mathcal{L}_{ELBO}(x)
=
\mathbb{E}_{q_\phi(z|x)}
[\log p_\theta(x|z)]
-
D_{KL}(q_\phi(z|x)\|p(z))
}
$$

Since gradient-based optimizers minimize a loss,
the negative ELBO is used:

$$
\boxed{
\mathcal{L}_{Negative\ ELBO}
=
-\mathbb{E}_{q_\phi(z|x)}
[\log p_\theta(x|z)]
+
D_{KL}(q_\phi(z|x)\|p(z))
}
$$

Defining the reconstruction loss as the negative
expected reconstruction log-likelihood:

$$
\mathcal{L}_{recon}
=
-\mathbb{E}_{q_\phi(z|x)}
[\log p_\theta(x|z)]
$$

The final standard VAE objective is:

$$
\boxed{
\mathcal{L}_{VAE}
=
\mathcal{L}_{recon}
+
\mathcal{L}_{KL}
}
$$



## 11. Extension to Beta-VAE

Beta-VAE introduces a weighting coefficient that controls the contribution of KL regularization.

The objective is:

\[
\boxed{
\mathcal{L}_{\beta}
=
\mathcal{L}_{recon}
+
\beta\mathcal{L}_{KL}
}
\]

The complete batch-level objective is:

\[
\boxed{
\widehat{\mathcal{L}}_{\beta}^{batch}
=
\frac{1}{B}
\sum_{b=1}^{B}
\left[
\sum_{i=1}^{784}
\ell(a_{b,i},x_{b,i})
+
\frac{\beta}{2}
\sum_{j=1}^{d}
\left(
\mu_{b,j}^2+\exp(v_{b,j})
-1-v_{b,j}
\right)
\right]
}
\]

### 11.1 Standard VAE

When:

\[
\beta=1
\]

The objective becomes:

\[
\mathcal{L}_{\beta=1}
=
\mathcal{L}_{recon}
+
\mathcal{L}_{KL}
\]

Therefore:

\[
\boxed{
\mathcal{L}_{\beta=1}
=
-\mathcal{L}_{ELBO}
}
\]

### 11.2 Increased KL Regularization

When:

\[
\beta>1
\]

The objective places greater emphasis on matching the approximate posterior to the prior.

This encourages stronger regularization of the latent space and may affect reconstruction quality.

### 11.3 Reduced KL Regularization

When:

\[
0<\beta<1
\]

The KL term has a smaller contribution to the total objective.

This weakens the regularization imposed on the latent distribution.

### 11.4 KL-Off Objective

When:

\[
\beta=0
\]

The objective reduces to:

\[
\boxed{
\mathcal{L}_{\beta=0}
=
\mathcal{L}_{recon}
}
\]

This removes explicit KL regularization from the training objective.

The stochastic encoder may still be present, so this configuration is not necessarily equivalent to a deterministic autoencoder.

---

## 12. Mapping Mathematical Objectives to PyTorch Implementation

The derived mathematical objectives are implemented in `src/loss.py`.

| Mathematical Component | PyTorch Implementation | Purpose |
|---|---|---|
| Reconstruction loss | `reconstruction_loss()` | Computes BCE reconstruction error |
| Gaussian KL divergence | `kl_divergence()` | Regularizes the approximate posterior |
| Negative ELBO | `negative_elbo()` | Computes reconstruction + KL |
| Beta-VAE | `beta_vae_loss()` | Applies beta-weighted KL regularization |
| Per-dimension KL | `kl_per_dimension()` | Measures individual latent dimension contributions |
| Loss monitoring | `loss_components()` | Returns individual and combined loss values |

### 12.1 Reconstruction Loss

Mathematical expression:

\[
\mathcal{L}_{recon}
=
\frac{1}{B}
\sum_{b=1}^{B}
\sum_{i=1}^{784}
\ell(a_{b,i},x_{b,i})
\]

Implementation:

```python
pixel_loss = F.binary_cross_entropy_with_logits(
    recon_logits, x, reduction="none"
)

image_loss = pixel_loss.flatten(start_dim=1).sum(dim=1)

return image_loss.mean()
```

### 12.2 KL Divergence

Mathematical expression:

\[
\mathcal{L}_{KL}
=
-\frac{1}{2B}
\sum_{b=1}^{B}
\sum_{j=1}^{d}
\left(
1+v_{b,j}-\mu_{b,j}^2-\exp(v_{b,j})
\right)
\]

Implementation:

```python
kl_per_dim = -0.5 * (
    1 + logvar - mu.pow(2) - logvar.exp()
)

kl_per_image = kl_per_dim.sum(dim=1)

return kl_per_image.mean()
```

### 12.3 Negative ELBO

Mathematical expression:

\[
\mathcal{L}_{VAE}
=
\mathcal{L}_{recon}
+
\mathcal{L}_{KL}
\]

Implementation:

```python
return recon + kl
```

### 12.4 Beta-VAE

Mathematical expression:

\[
\mathcal{L}_{\beta}
=
\mathcal{L}_{recon}
+
\beta\mathcal{L}_{KL}
\]

Implementation:

```python
return recon + beta * kl
```

---

## 13. Mathematical Sanity Checks

The following properties can be used to verify the mathematical and numerical behavior of the loss implementation.

### 13.1 Zero KL Condition

When:

\[
\mu=0,\qquad \text{logvar}=0
\]

The approximate posterior becomes identical to the standard normal prior.

Therefore:

\[
D_{KL}(q_\phi(z\mid x)\|p(z))=0
\]

### 13.2 Non-Negative KL Divergence

KL divergence satisfies:

\[
D_{KL}(q\|p)\geq0
\]

The computed KL loss should therefore be non-negative, apart from negligible floating-point errors.

### 13.3 Beta Equals One

When:

\[
\beta=1
\]

The Beta-VAE objective becomes the standard Negative ELBO:

\[
\mathcal{L}_{\beta-VAE}
=
\mathcal{L}_{Negative\ ELBO}
\]

### 13.4 Per-Dimension KL Consistency

The sum of average KL contributions across latent dimensions should equal the scalar KL divergence:

\[
\sum_{j=1}^{d}\overline{KL}_j
=
\mathcal{L}_{KL}
\]

These properties can be tested using unit tests in `tests/test_loss.py`.




