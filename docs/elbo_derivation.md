
# Mathematical Derivation of the Evidence Lower Bound (ELBO)

## 1. Probabilistic Formulation of Variational Autoencoder

A Variational Autoencoder (VAE) is a probabilistic
generative model that learns a latent representation
of observed data.

Let:

- $x$ denote an observed input image.
- $z$ denote a continuous latent variable.
- $\theta$ denote the decoder parameters.
- $\phi$ denote the encoder parameters.

The joint probability distribution is defined as:

$$
p_\theta(x,z)=p_\theta(x\mid z)p(z)
$$

The latent prior is assumed to be a standard
multivariate Gaussian distribution:

$$
p(z)=\mathcal{N}(0,I)
$$

The generative process is defined by:

$$
z\sim p(z)
$$

$$
x\sim p_\theta(x\mid z)
$$

The objective is to learn the parameters that
maximize the likelihood of the observed data.

---

## 2. Marginal Likelihood

The marginal likelihood is obtained by integrating
the joint distribution over the latent space:

$$
p_\theta(x)
=
\int p_\theta(x,z)\,dz
$$

Substituting the joint distribution:

$$
p_\theta(x)
=
\int p_\theta(x\mid z)p(z)\,dz
$$

Taking the logarithm:

$$
\log p_\theta(x)
=
\log\int p_\theta(x\mid z)p(z)\,dz
$$

For a nonlinear neural-network decoder, this
integral is generally analytically intractable.

Consequently, directly maximizing the marginal
log-likelihood becomes computationally difficult.

---

## 3. Variational Inference

According to Bayes' theorem, the true posterior is:

$$
p_\theta(z\mid x)
=
\frac{p_\theta(x\mid z)p(z)}
{p_\theta(x)}
$$

Since the marginal likelihood is intractable,
evaluating the true posterior is also difficult.

Variational inference introduces a tractable
approximate posterior:

$$
q_\phi(z\mid x)
$$

The encoder parameterizes this approximate posterior
as a diagonal Gaussian distribution:

$$
q_\phi(z\mid x)
=
\mathcal{N}
\left(
\mu_\phi(x),
\operatorname{diag}(\sigma_\phi^2(x))
\right)
$$

The encoder predicts two vectors:

$$
\mu=\mu_\phi(x)
$$

$$
\text{logvar}=\log\sigma_\phi^2(x)
$$

The variance can be recovered as:

$$
\sigma^2=\exp(\text{logvar})
$$

This parameterization ensures that the variance
remains positive.

---

## 4. Derivation of the Evidence Lower Bound

### 4.1 Introducing the Approximate Posterior

Starting from the marginal log-likelihood:

$$
\log p_\theta(x)
=
\log\int p_\theta(x,z)\,dz
$$

Multiplying and dividing the integrand by the
approximate posterior:

$$
\log p_\theta(x)
=
\log\int
q_\phi(z\mid x)
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\,dz
$$

Using the definition of expectation:

$$
\log p_\theta(x)
=
\log
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\right]
$$

### 4.2 Applying Jensen's Inequality

The logarithm is a concave function.

Therefore, Jensen's inequality states that:

$$
\log\mathbb{E}[Y]
\geq
\mathbb{E}[\log Y]
$$

Applying Jensen's inequality gives:

$$
\log p_\theta(x)
\geq
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\right]
$$

The right-hand side defines the Evidence Lower Bound:

$$
\mathcal{L}_{ELBO}(x)
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{p_\theta(x,z)}
{q_\phi(z\mid x)}
\right]
$$

### 4.3 Expanding the Joint Distribution

Using:

$$
p_\theta(x,z)
=
p_\theta(x\mid z)p(z)
$$

Substitute into the ELBO expression and expand
the logarithm of the ratio into separate terms.


The final expression is:

$$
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
$$

Hence:

$$
\log p_\theta(x)
\geq
\mathcal{L}_{ELBO}(x)
$$

The ELBO consists of two components:

1. Expected reconstruction log-likelihood.
2. KL divergence between the approximate posterior
   and the latent prior.

---

## 5. Relationship Between ELBO and Marginal Likelihood

Consider the KL divergence between the approximate
posterior and the true posterior:

$$
D_{KL}
\left(
q_\phi(z\mid x)
\|p_\theta(z\mid x)
\right)
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{q_\phi(z\mid x)}
{p_\theta(z\mid x)}
\right]
$$

Using Bayes' theorem:

$$
p_\theta(z\mid x)
=
\frac{p_\theta(x,z)}
{p_\theta(x)}
$$

Substituting this posterior into the KL expression
and expanding the logarithm gives the relationship
between the ELBO and the marginal likelihood.

The resulting identity is:

$$
\boxed{
\log p_\theta(x)
=
\mathcal{L}_{ELBO}(x)
+
D_{KL}
\left(
q_\phi(z\mid x)
\|p_\theta(z\mid x)
\right)
}
$$

Since KL divergence is non-negative:

$$
D_{KL}(q\|p)\geq0
$$

It follows that:

$$
\log p_\theta(x)
\geq
\mathcal{L}_{ELBO}(x)
$$

The lower bound becomes tight when:

$$
q_\phi(z\mid x)=p_\theta(z\mid x)
$$

almost everywhere.

---

## 6. Derivation of Reconstruction Loss

Fashion-MNIST images have dimensions of:

$$
28\times28=784
$$

The pixel intensities are normalized to $[0,1]$.

Let the decoder output raw logits:

$$
a=f_\theta(z)
$$

The reconstructed pixel probabilities are:

$$
\hat{x}_i
=
\operatorname{sigmoid}(a_i)
$$

where:

$$
\operatorname{sigmoid}(a_i)
=
\frac{1}{1+\exp(-a_i)}
$$

### 6.1 Bernoulli Likelihood

For binary observations, assuming conditional
independence between pixels:

$$
p_\theta(x\mid z)
=
\prod_{i=1}^{784}
\hat{x}_i^{x_i}
(1-\hat{x}_i)^{1-x_i}
$$

Taking the logarithm converts the product into
a summation.

[Independently expand the logarithm and derive
the negative log-likelihood.]

### 6.2 Binary Cross-Entropy

The resulting reconstruction objective is:

$$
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
$$

For normalized grayscale Fashion-MNIST pixels,
this expression is used as a soft-target BCE
reconstruction objective rather than a literal
Bernoulli probability mass function for continuous
pixel intensities.

### 6.3 Numerically Stable BCE with Logits

The binary cross-entropy for a single pixel can
also be expressed directly using its logit:

$$
\ell(a,x)
=
\max(a,0)-ax+
\log(1+\exp(-|a|))
$$

This formulation avoids explicitly calculating
the logarithm of sigmoid probabilities.

### 6.4 Batch-Level Reconstruction Loss

For a batch of $B$ images:

$$
\boxed{
\mathcal{L}_{recon}^{batch}
=
\frac{1}{B}
\sum_{b=1}^{B}
\sum_{i=1}^{784}
\ell(a_{b,i},x_{b,i})
}
$$

The loss is summed over all pixels within each
image and averaged over the batch.

---

## 7. Closed-Form Derivation of Gaussian KL Divergence

The general definition of KL divergence is:

$$
D_{KL}(q\|p)
=
\int q(z)
\log\frac{q(z)}{p(z)}
\,dz
$$

Equivalently:

$$
D_{KL}(q\|p)
=
\mathbb{E}_{q}
[\log q(z)-\log p(z)]
$$

For the VAE, the approximate posterior is:

$$
q_\phi(z\mid x)
=
\mathcal{N}
(\mu,\operatorname{diag}(\sigma^2))
$$

The prior is:

$$
p(z)=\mathcal{N}(0,I)
$$

### 7.1 Log-Density of the Approximate Posterior

For a single latent dimension:

$$
q(z_j)
=
\frac{1}{\sqrt{2\pi\sigma_j^2}}
\exp
\left(
-\frac{(z_j-\mu_j)^2}{2\sigma_j^2}
\right)
$$

Taking the logarithm:

$$
\log q(z_j)
=
-\frac{1}{2}\log(2\pi)
-\frac{1}{2}\log\sigma_j^2
-\frac{(z_j-\mu_j)^2}{2\sigma_j^2}
$$

### 7.2 Log-Density of the Prior

For a standard normal distribution:

$$
p(z_j)
=
\frac{1}{\sqrt{2\pi}}
\exp
\left(
-\frac{z_j^2}{2}
\right)
$$

Taking the logarithm:

$$
\log p(z_j)
=
-\frac{1}{2}\log(2\pi)
-\frac{z_j^2}{2}
$$

### 7.3 Evaluating the KL Expectation

Substitute both log-densities into:

$$
D_{KL}(q_j\|p_j)
=
\mathbb{E}_{q_j}
[\log q(z_j)-\log p(z_j)]
$$

Use the following Gaussian expectation identities:

$$
\mathbb{E}_q[z_j]=\mu_j
$$

$$
\mathbb{E}_q[(z_j-\mu_j)^2]=\sigma_j^2
$$

$$
\mathbb{E}_q[z_j^2]
=
\mu_j^2+\sigma_j^2
$$

[Independently substitute the expectations,
cancel common terms, and simplify.]

The KL divergence for one latent dimension is:

$$
D_{KL}(q_j\|p_j)
=
\frac{1}{2}
\left(
\mu_j^2+\sigma_j^2
-1-\log\sigma_j^2
\right)
$$

### 7.4 Multidimensional KL Divergence

Because the approximate posterior has diagonal
covariance and the prior has independent dimensions,
the total KL divergence is the sum across all
latent dimensions:

$$
\boxed{
D_{KL}(q_\phi(z\mid x)\|p(z))
=
\frac{1}{2}
\sum_{j=1}^{d}
\left(
\mu_j^2+\sigma_j^2
-1-\log\sigma_j^2
\right)
}
$$

### 7.5 Log-Variance Representation

Let:

$$
v_j=\log\sigma_j^2
$$

Therefore:

$$
\sigma_j^2=\exp(v_j)
$$

Substituting into the analytical KL expression:

$$
D_{KL}
=
\frac{1}{2}
\sum_{j=1}^{d}
\left(
\mu_j^2+\exp(v_j)-1-v_j
\right)
$$

Rearranging:

$$
\boxed{
D_{KL}
=
-\frac{1}{2}
\sum_{j=1}^{d}
\left(
1+v_j-\mu_j^2-\exp(v_j)
\right)
}
$$

### 7.6 Batch-Level KL Divergence

For a batch of $B$ observations:

$$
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
$$

### 7.7 Per-Dimension KL Divergence

The KL contribution of latent dimension $j$ is:

$$
KL_{b,j}
=
\frac{1}{2}
\left(
\mu_{b,j}^2+\exp(v_{b,j})
-1-v_{b,j}
\right)
$$

The mean KL contribution of dimension $j$
across the batch is:

$$
\overline{KL}_j
=
\frac{1}{B}
\sum_{b=1}^{B}KL_{b,j}
$$

Therefore:

$$
\mathcal{L}_{KL}^{batch}
=
\sum_{j=1}^{d}\overline{KL}_j
$$

### 7.8 Zero KL Condition

If the approximate posterior equals the prior:

$$
\mu_j=0
$$

$$
\sigma_j^2=1
$$

$$
v_j=\log1=0
$$

Substitution gives:

$$
KL_j
=
\frac{1}{2}(0+1-1-0)
=
0
$$

Consequently:

$$
D_{KL}=0
$$

---

## 8. Reparameterization Trick

The approximate posterior is defined as:

$$
z\sim\mathcal{N}(\mu,\operatorname{diag}(\sigma^2))
$$

Direct sampling makes differentiation through
the stochastic sampling operation difficult.

The reparameterization trick introduces an
independent standard Gaussian noise variable:

$$
\epsilon\sim\mathcal{N}(0,I)
$$

The latent variable is then expressed as:

$$
\boxed{
z=\mu+\sigma\odot\epsilon
}
$$

where $\odot$ denotes element-wise multiplication.

Since:

$$
v=\log\sigma^2
$$

the standard deviation is:

$$
\sigma=\exp\left(\frac{v}{2}\right)
$$

Therefore:

$$
\boxed{
z
=
\mu+
\exp\left(\frac{v}{2}\right)
\odot\epsilon
}
$$

### 8.1 Distribution Preservation

The expected value of the transformed variable is:

$$
\mathbb{E}[z]=\mu
$$

Its covariance is:

$$
\operatorname{Cov}(z)
=
\operatorname{diag}(\sigma^2)
$$

Thus, the transformed variable follows the
required approximate posterior distribution.

### 8.2 Gradient Propagation

For an individual latent dimension:

$$
\frac{\partial z_j}{\partial\mu_j}=1
$$

$$
\frac{\partial z_j}{\partial v_j}
=
\frac{1}{2}
\exp\left(\frac{v_j}{2}\right)
\epsilon_j
$$

These derivatives allow gradients to propagate
through the latent representation to the
encoder parameters.

---

## 9. Monte Carlo Estimation of the ELBO

The reconstruction term contains an expectation:

$$
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
$$

This expectation can be approximated using
$K$ samples from the approximate posterior:

$$
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
\approx
\frac{1}{K}
\sum_{k=1}^{K}
\log p_\theta(x\mid z^{(k)})
$$

where:

$$
z^{(k)}
=
\mu+\sigma\odot\epsilon^{(k)}
$$

$$
\epsilon^{(k)}\sim\mathcal{N}(0,I)
$$

For one latent sample per observation:

$$
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
\approx
\log p_\theta(x\mid z^{(1)})
$$

The Gaussian KL term is evaluated analytically
and does not require Monte Carlo estimation.

---

## 10. Negative ELBO Objective

The VAE learning objective is to maximize:

$$
\max_{\theta,\phi}
\mathcal{L}_{ELBO}
$$

Since gradient-based optimizers minimize a loss,
the negative ELBO is used:

$$
\mathcal{L}_{VAE}
=
-\mathcal{L}_{ELBO}
$$

Substituting the ELBO expression:

$$
\mathcal{L}_{VAE}
=
-\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
+
D_{KL}
\left(
q_\phi(z\mid x)\|p(z)
\right)
$$

Defining:

$$
\mathcal{L}_{recon}
=
-\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
$$

and:

$$
\mathcal{L}_{KL}
=
D_{KL}
\left(
q_\phi(z\mid x)\|p(z)
\right)
$$

The final standard VAE objective becomes:

$$
\boxed{
\mathcal{L}_{VAE}
=
\mathcal{L}_{recon}
+
\mathcal{L}_{KL}
}
$$

For a batch of observations, using one latent
sample per observation:

$$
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
$$

---

## 11. Extension to Beta-VAE

The beta-VAE introduces a weighting coefficient
that controls the contribution of KL regularization:

$$
\boxed{
\mathcal{L}_{\beta}
=
\mathcal{L}_{recon}
+
\beta\mathcal{L}_{KL}
}
$$

The complete batch-level objective is:

$$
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
$$

### 11.1 Standard VAE

When:

$$
\beta=1
$$

The objective becomes:

$$
\mathcal{L}_{\beta=1}
=
\mathcal{L}_{recon}
+
\mathcal{L}_{KL}
$$

Therefore:

$$
\mathcal{L}_{\beta=1}
=
-\mathcal{L}_{ELBO}
$$

### 11.2 Increased KL Regularization

When beta is greater than one, the objective
places greater emphasis on matching the
approximate posterior to the prior.

This can reduce the information capacity of
the latent representation and may affect
reconstruction quality.

### 11.3 KL-Off Objective

When:

$$
\beta=0
$$

The objective reduces to:

$$
\mathcal{L}_{\beta=0}
=
\mathcal{L}_{recon}
$$

This removes explicit KL regularization from
the training objective.

The stochastic encoder may still be present,
so this configuration is not necessarily
equivalent to a deterministic autoencoder.

### 11.4 Project Configuration

The project considers:

$$
\beta\in\{1,2,8\}
$$

with an additional KL-off diagnostic:

$$
\beta=0
$$

The latent dimensionalities are:

$$
d\in\{2,8\}
$$

The standard negative ELBO remains distinct
from the beta-weighted training objective
whenever beta differs from one.

---

## 12. Summary of Mathematical Objectives

| Component | Mathematical expression |
|---|---|
| Marginal likelihood | $p_\theta(x)=\int p_\theta(x,z)\,dz$ |
| Approximate posterior | $q_\phi(z\mid x)=\mathcal{N}(\mu,\operatorname{diag}(\sigma^2))$ |
| Prior | $p(z)=\mathcal{N}(0,I)$ |
| Reparameterization | $z=\mu+\sigma\odot\epsilon$ |
| Reconstruction loss | Negative reconstruction log-likelihood / BCE objective |
| KL divergence | Analytical Gaussian KL |
| ELBO | Expected reconstruction log-likelihood minus KL |
| Negative ELBO | Reconstruction loss plus KL |
| Beta-VAE | Reconstruction loss plus beta-weighted KL |


## 13. References

1. Kingma, D. P., and Welling, M. (2014).
   Auto-Encoding Variational Bayes.
   International Conference on Learning Representations.
   https://arxiv.org/abs/1312.6114

2. Higgins, I., et al. (2017).
   beta-VAE: Learning Basic Visual Concepts with
   a Constrained Variational Framework.
   International Conference on Learning Representations.
   https://openreview.net/forum?id=Sy2fzU9gl

3. Xiao, H., Rasul, K., and Vollgraf, R. (2017).
   Fashion-MNIST: A Novel Image Dataset for
   Benchmarking Machine Learning Algorithms.
   https://arxiv.org/abs/1708.07747

