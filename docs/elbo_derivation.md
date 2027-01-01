# Mathematical Derivation of the Evidence Lower Bound (ELBO)

## 1. Probabilistic Formulation of Variational Autoencoder

A Variational Autoencoder (VAE) is a probabilistic generative model that learns a continuous latent representation of observed data. Unlike a conventional autoencoder, a VAE learns a probability distribution over the latent space rather than mapping each input to a single deterministic latent vector.

Let:

- $`x`$ denote an observed input image.
- $`z`$ denote a continuous latent variable.
- $`\theta`$ denote the decoder parameters.
- $`\phi`$ denote the encoder parameters.

The joint probability distribution is defined as:

```math
p_\theta(x,z)=p_\theta(x\mid z)p(z)
```

where:

- $`p(z)`$ is the prior distribution over latent variables.
- $`p_\theta(x\mid z)`$ is the conditional likelihood of generating the observation from the latent variable.

The latent prior is assumed to be a standard multivariate Gaussian distribution:

```math
p(z)=\mathcal{N}(0,I)
```

The generative process is:

```math
z\sim p(z)
```

```math
x\sim p_\theta(x\mid z)
```

The objective is to learn the model parameters that maximize the likelihood of the observed data.

---

## 2. Marginal Likelihood

The marginal likelihood, also known as the evidence, is obtained by integrating the joint distribution over the latent space:

```math
p_\theta(x)=\int p_\theta(x,z)\,dz
```

Substituting the joint distribution:

```math
p_\theta(x)=\int p_\theta(x\mid z)p(z)\,dz
```

Taking the logarithm:

```math
\log p_\theta(x) = \log\int p_\theta(x\mid z)p(z)\,dz
```

For a nonlinear neural-network decoder, this integral is generally analytically intractable.

Consequently, directly maximizing the marginal log-likelihood becomes computationally difficult.

To address this problem, variational inference introduces an approximate posterior distribution.

---

## 3. Variational Inference

According to Bayes' theorem, the true posterior distribution is:

```math
p_\theta(z\mid x) = \frac{p_\theta(x\mid z)p(z)} {p_\theta(x)}
```

Since the marginal likelihood is difficult to compute, evaluating the true posterior is also challenging.

Variational inference introduces a tractable approximate posterior:

```math
q_\phi(z\mid x)
```

The encoder parameterizes this approximate posterior as a diagonal Gaussian distribution:

```math
q_\phi(z\mid x) = \mathcal{N} \left( \mu_\phi(x), \mathrm{diag}(\sigma_\phi^2(x)) \right)
```

The encoder predicts two vectors:

```math
\mu=\mu_\phi(x)
```

```math
\text{logvar}=\log\sigma_\phi^2(x)
```

The variance can be recovered as:

```math
\sigma^2=\exp(\text{logvar})
```

The standard deviation is therefore:

```math
\sigma=\exp\left(\frac{\text{logvar}}{2}\right)
```

This parameterization allows the encoder to represent the approximate posterior using its mean and log-variance.

---

## 4. Derivation of the Evidence Lower Bound (ELBO)

### 4.1 Introducing the Approximate Posterior

Starting from the marginal log-likelihood:

```math
\log p_\theta(x) = \log\int p_\theta(x,z)\,dz
```

Multiplying and dividing the integrand by the approximate posterior:

```math
\log p_\theta(x) = \log\int q_\phi(z\mid x) \frac{p_\theta(x,z)} {q_\phi(z\mid x)} \,dz
```

Using the definition of expectation:

```math
\log p_\theta(x) = \log \mathbb{E}_{q_\phi(z\mid x)} \left[ \frac{p_\theta(x,z)} {q_\phi(z\mid x)} \right]
```

### 4.2 Applying Jensen's Inequality

The logarithm is a concave function.

Therefore, Jensen's inequality states that:

```math
\log\mathbb{E}[Y] \geq \mathbb{E}[\log Y]
```

Applying Jensen's inequality:

```math
\log p_\theta(x) \geq \mathbb{E}_{q_\phi(z\mid x)} \left[ \log \frac{p_\theta(x,z)} {q_\phi(z\mid x)} \right]
```

The right-hand side defines the Evidence Lower Bound:

```math
\mathcal{L}_{ELBO}(x) = \mathbb{E}_{q_\phi(z\mid x)} \left[ \log \frac{p_\theta(x,z)} {q_\phi(z\mid x)} \right]
```

Thus:

```math
\boxed{ \log p_\theta(x)\geq\mathcal{L}_{ELBO}(x) }
```

### 4.3 Expanding the Joint Distribution

Recall that:

```math
p_\theta(x,z)=p_\theta(x\mid z)p(z)
```

  Substituting into the ELBO:  

```math
\mathcal{L}_{ELBO}(x)
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{p_\theta(x\mid z)p(z)}
{q_\phi(z\mid x)}
\right]
```

  Using logarithm properties:  

```math
\mathcal{L}_{ELBO}(x)
=
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
+
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log\frac{p(z)}{q_\phi(z\mid x)}
\right]
```

  The second term is the negative KL divergence:  

```math
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log\frac{p(z)}{q_\phi(z\mid x)}
\right]
=
-D_{KL}
\left(
q_\phi(z\mid x)\|p(z)
\right)
```

  Therefore, the final ELBO expression is:  

```math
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
```

The ELBO consists of two main components:

1. Expected reconstruction log-likelihood.
2. KL divergence between the approximate posterior and the latent prior.

The first term encourages accurate reconstruction, while the second regularizes the latent distribution.

---

## 5. Relationship Between ELBO and Marginal Likelihood

Consider the KL divergence between the approximate posterior and the true posterior:

```math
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
```

  Using Bayes' theorem:  

```math
p_\theta(z\mid x)
=
\frac{p_\theta(x,z)}
{p_\theta(x)}
```

  Substituting:  

```math
D_{KL}
=
\mathbb{E}_{q_\phi(z\mid x)}
\left[
\log
\frac{q_\phi(z\mid x)p_\theta(x)}
{p_\theta(x,z)}
\right]
```

  Expanding the logarithm:  

```math
D_{KL}
=
\mathbb{E}_{q_\phi(z\mid x)}
[\log q_\phi(z\mid x)]
+
\log p_\theta(x)
-
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x,z)]
```

Rearranging:

```math
\log p_\theta(x) = \mathbb{E}_{q_\phi(z\mid x)} \left[ \log \frac{p_\theta(x,z)} {q_\phi(z\mid x)} \right] + D_{KL} \left( q_\phi(z\mid x)\Vert{}p_\theta(z\mid x) \right)
```

Since the expectation is the ELBO:

```math
\boxed{ \log p_\theta(x) = \mathcal{L}_{ELBO}(x) + D_{KL} \left( q_\phi(z\mid x)\Vert{}p_\theta(z\mid x) \right) }
```

KL divergence is always non-negative:

```math
D_{KL}(q\Vert{}p)\geq0
```

Therefore:

```math
\log p_\theta(x)\geq\mathcal{L}_{ELBO}(x)
```

The lower bound becomes tight when the approximate posterior matches the true posterior:

```math
q_\phi(z\mid x)=p_\theta(z\mid x)
```

almost everywhere.

---

## 6. Derivation of Reconstruction Loss

### 6.1 Fashion-MNIST Input Representation

Fashion-MNIST images have dimensions:

```math
28\times28=784
```

The pixel intensities are normalized to the range:

```math
x_i\in[0,1]
```

Let the decoder output raw logits:

```math
a=f_\theta(z)
```

The reconstructed pixel probabilities are obtained using the sigmoid function:

```math
\hat{x}_i=\mathrm{sigmoid}(a_i)
```

where:

```math
\mathrm{sigmoid}(a_i) = \frac{1}{1+\exp(-a_i)}
```

### 6.2 Bernoulli Likelihood

Assuming conditional independence between pixels, the decoder likelihood is modeled using a product of Bernoulli distributions:

```math
p_\theta(x\mid z) = \prod_{i=1}^{784} \hat{x}_i^{x_i} (1-\hat{x}_i)^{1-x_i}
```

Taking the logarithm converts the product into a summation:

```math
\log p_\theta(x\mid z) = \log \prod_{i=1}^{784} \hat{x}_i^{x_i} (1-\hat{x}_i)^{1-x_i}
```

Using the logarithm of a product:

```math
\log p_\theta(x\mid z) = \sum_{i=1}^{784} \log \left[ \hat{x}_i^{x_i} (1-\hat{x}_i)^{1-x_i} \right]
```

Applying logarithm properties:

```math
\log p_\theta(x\mid z) = \sum_{i=1}^{784} \left[ x_i\log\hat{x}_i + (1-x_i)\log(1-\hat{x}_i) \right]
```

The negative log-likelihood becomes:

```math
-\log p_\theta(x\mid z) = -\sum_{i=1}^{784} \left[ x_i\log\hat{x}_i + (1-x_i)\log(1-\hat{x}_i) \right]
```

### 6.3 Binary Cross-Entropy

The resulting reconstruction objective is:

```math
\boxed{ \mathcal{L}_{recon} = -\sum_{i=1}^{784} \left[ x_i\log\hat{x}_i + (1-x_i)\log(1-\hat{x}_i) \right] }
```

This is the Binary Cross-Entropy (BCE) reconstruction objective.

For normalized grayscale Fashion-MNIST images, BCE is commonly used with pixel values in $`[0,1]`$ as soft targets. This is a practical reconstruction objective based on the Bernoulli likelihood formulation.

### 6.4 Why a Bernoulli Likelihood

The pixels lie in $`[0,1]`$ and the sigmoid output lies in the same range. The Bernoulli choice also gives the BCE loss, whose gradient with respect to the logit is simply $`\hat{x}_i-x_i`$. A fixed-variance Gaussian would give a scaled squared error instead, and the chosen variance would change the weight of reconstruction against KL. That would mix with the effect of $`\beta`$, which this project studies.

**Limitation:** Fashion-MNIST pixels are grayscale, not binary, so the Bernoulli expression is not a normalized density over $`[0,1]`$. Because BCE is linear in $`x_i`$, it equals the expected loss on a binary image $`b`$ whose pixels are drawn with $`b_i\sim\mathrm{Bernoulli}(x_i)`$:

```math
\ell(a_i,x_i)=\mathbb{E}_{b_i}\left[-\log p(b_i\mid a_i)\right]
```

The reported value is therefore a bound for this randomly binarized data, not the exact log-likelihood of the grayscale image.

---

## 7. Closed-Form Derivation of Gaussian KL Divergence

The KL divergence measures how different the approximate posterior distribution is from the prior distribution.

Its general definition is:

```math
D_{KL}(q\Vert{}p) = \int q(z)\log\frac{q(z)}{p(z)}\,dz
```

Equivalently:

```math
D_{KL}(q\Vert{}p) = \mathbb{E}_{q} [\log q(z)-\log p(z)]
```

For the VAE, the approximate posterior is:

```math
q_\phi(z\mid x) = \mathcal{N} (\mu,\mathrm{diag}(\sigma^2))
```

The prior is:

```math
p(z)=\mathcal{N}(0,I)
```

### 7.1 Log-Density of the Approximate Posterior

For a single latent dimension:

```math
q(z_j) = \frac{1}{\sqrt{2\pi\sigma_j^2}} \exp \left( -\frac{(z_j-\mu_j)^2}{2\sigma_j^2} \right)
```

Taking the logarithm:

```math
\log q(z_j) = -\frac{1}{2}\log(2\pi) -\frac{1}{2}\log\sigma_j^2 -\frac{(z_j-\mu_j)^2}{2\sigma_j^2}
```

### 7.2 Log-Density of the Prior

For a standard normal distribution:

```math
p(z_j) = \frac{1}{\sqrt{2\pi}} \exp\left(-\frac{z_j^2}{2}\right)
```

Taking the logarithm:

```math
\log p(z_j) = -\frac{1}{2}\log(2\pi) -\frac{z_j^2}{2}
```

### 7.3 Evaluating the KL Expectation

Substitute both log-densities into the KL definition:

```math
D_{KL}(q_j\Vert{}p_j) = \mathbb{E}_{q_j} [\log q(z_j)-\log p(z_j)]
```

Expanding:

```math
D_{KL}(q_j\Vert{}p_j) = \mathbb{E}_{q_j} \left[ -\frac{1}{2}\log\sigma_j^2 -\frac{(z_j-\mu_j)^2}{2\sigma_j^2} +\frac{z_j^2}{2} \right]
```

The common $`-\frac12\log(2\pi)`$ terms cancel.

Using the Gaussian expectation identities:

```math
\mathbb{E}_q[z_j]=\mu_j
```

```math
\mathbb{E}_q[(z_j-\mu_j)^2]=\sigma_j^2
```

```math
\mathbb{E}_q[z_j^2] = \mu_j^2+\sigma_j^2
```

Substituting:

```math
D_{KL}(q_j\Vert{}p_j) = -\frac{1}{2}\log\sigma_j^2 -\frac{1}{2\sigma_j^2}\sigma_j^2 +\frac{1}{2}(\mu_j^2+\sigma_j^2)
```

Simplifying:

```math
D_{KL}(q_j\Vert{}p_j) = -\frac{1}{2}\log\sigma_j^2 -\frac{1}{2} +\frac{1}{2}\mu_j^2 +\frac{1}{2}\sigma_j^2
```

Therefore:

```math
\boxed{ D_{KL}(q_j\Vert{}p_j) = \frac{1}{2} \left( \mu_j^2+\sigma_j^2-1-\log\sigma_j^2 \right) }
```

### 7.4 Multidimensional KL Divergence

Because the approximate posterior has diagonal covariance and the prior has independent dimensions, the total KL divergence is the sum across all $`d`$ latent dimensions:

```math
\boxed{ D_{KL}(q_\phi(z\mid x)\Vert{}p(z)) = \frac{1}{2} \sum_{j=1}^{d} \left( \mu_j^2+\sigma_j^2-1-\log\sigma_j^2 \right) }
```

### 7.5 Log-Variance Representation

The encoder predicts log variance:

```math
v_j=\log\sigma_j^2
```

Therefore:

```math
\sigma_j^2=\exp(v_j)
```

Substituting into the analytical KL expression:

```math
D_{KL} = \frac{1}{2} \sum_{j=1}^{d} \left( \mu_j^2+\exp(v_j)-1-v_j \right)
```

Rearranging:

```math
\boxed{ D_{KL} = -\frac{1}{2} \sum_{j=1}^{d} \left( 1+v_j-\mu_j^2-\exp(v_j) \right) }
```



### 7.6 Zero KL Condition

If the approximate posterior equals the standard normal prior:

```math
\mu_j=0
```

```math
\sigma_j^2=1
```

Then:

```math
v_j=\log 1=0
```

Substituting:

```math
KL_j = \frac{1}{2}(0+1-1-0) =0
```

Consequently:

```math
\boxed{D_{KL}=0}
```

This is an important mathematical sanity check.

---

## 8. Reparameterization Trick

The approximate posterior is defined as:

```math
z\sim\mathcal{N}(\mu,\mathrm{diag}(\sigma^2))
```

Direct sampling makes differentiation through the stochastic sampling operation difficult.

The reparameterization trick introduces an independent standard Gaussian noise variable:

```math
\epsilon\sim\mathcal{N}(0,I)
```

The latent variable is then expressed as:

```math
\boxed{ z=\mu+\sigma\odot\epsilon }
```

where $`\odot`$ denotes element-wise multiplication.

Since:

```math
v=\log\sigma^2
```

the standard deviation is:

```math
\sigma=\exp\left(\frac{v}{2}\right)
```

Therefore:

```math
\boxed{ z=\mu+\exp\left(\frac{v}{2}\right)\odot\epsilon }
```

The difficulty is that the expectation itself depends on $`\phi`$, so the gradient cannot simply be moved inside it:

```math
\nabla_\phi\,\mathbb{E}_{q_\phi(z\mid x)}[f(z)]\neq\mathbb{E}_{q_\phi(z\mid x)}[\nabla_\phi f(z)]
```

Here $`f(z)=\log p_\theta(x\mid z)`$. After the substitution, the randomness comes from $`\epsilon`$, whose distribution does not depend on $`\phi`$, so the exchange is valid:

```math
\nabla_\phi\,\mathbb{E}_{q_\phi(z\mid x)}[f(z)]=\mathbb{E}_{\epsilon\sim\mathcal{N}(0,I)}\left[\nabla_\phi f(\mu+\sigma\odot\epsilon)\right]
```

A shifted and scaled Gaussian is still Gaussian, so $`z`$ has exactly the distribution $`q_\phi(z\mid x)`$.

### 8.1 Distribution Preservation

The expected value of the transformed variable is:

```math
\mathbb{E}[z] = \mathbb{E}[\mu+\sigma\odot\epsilon]
```

Since $`\mu`$ and $`\sigma`$ are fixed with respect to the random noise and $`\mathbb{E}[\epsilon]=0`$:

```math
\boxed{\mathbb{E}[z]=\mu}
```

Its covariance is:

```math
\mathrm{Cov}(z) = \mathrm{diag}(\sigma^2)
```

Thus, the transformed variable follows the required approximate posterior distribution.

### 8.2 Gradient Propagation

For an individual latent dimension:

```math
z_j=\mu_j+\exp\left(\frac{v_j}{2}\right)\epsilon_j
```

The derivative with respect to the mean is:

```math
\boxed{ \frac{\partial z_j}{\partial\mu_j}=1 }
```

The derivative with respect to the log variance is:

```math
\boxed{ \frac{\partial z_j}{\partial v_j} = \frac{1}{2} \exp\left(\frac{v_j}{2}\right)\epsilon_j }
```

These derivatives allow gradients to propagate through the latent representation to the encoder parameters.

---

## 9. Monte Carlo Estimation of the ELBO

The reconstruction term contains an expectation:

```math
\mathbb{E}_{q_\phi(z\mid x)} [\log p_\theta(x\mid z)]
```

This expectation can be approximated using $`K`$ samples from the approximate posterior:

```math
\mathbb{E}_{q_\phi(z\mid x)} [\log p_\theta(x\mid z)] \approx \frac{1}{K} \sum_{k=1}^{K} \log p_\theta(x\mid z^{(k)})
```

where:

```math
z^{(k)} = \mu+\sigma\odot\epsilon^{(k)}
```

and:

```math
\epsilon^{(k)}\sim\mathcal{N}(0,I)
```

For one latent sample per observation:

```math
\mathbb{E}_{q_\phi(z\mid x)} [\log p_\theta(x\mid z)] \approx \log p_\theta(x\mid z^{(1)})
```

The Gaussian KL term is evaluated analytically and does not require Monte Carlo estimation.

---

## 10. Negative ELBO Objective

The VAE learning objective is to maximize:

```math
\max_{\theta,\phi} \mathcal{L}_{ELBO}
```

Since gradient-based optimizers minimize a loss, the negative ELBO is used:

```math
\mathcal{L}_{VAE} = -\mathcal{L}_{ELBO}
```

Substituting the ELBO expression:

```math
\mathcal{L}_{VAE} = -\mathbb{E}_{q_\phi(z\mid x)} [\log p_\theta(x\mid z)] + D_{KL} \left( q_\phi(z\mid x)\Vert{}p(z) \right)
```

Defining the reconstruction loss:

```math
\mathcal{L}_{recon} = -\mathbb{E}_{q_\phi(z\mid x)} [\log p_\theta(x\mid z)]
```

And the KL loss:

```math
\mathcal{L}_{KL} = D_{KL} \left( q_\phi(z\mid x)\Vert{}p(z) \right)
```

The final standard VAE objective becomes:

```math
\boxed{ \mathcal{L}_{VAE} = \mathcal{L}_{recon} + \mathcal{L}_{KL} }
```

For a batch of observations, using one latent sample per observation:

```math
\boxed{ \widehat{\mathcal{L}}_{VAE}^{batch} = \frac{1}{B} \sum_{b=1}^{B} \left[ \sum_{i=1}^{784} \ell(a_{b,i},x_{b,i}) + \frac{1}{2} \sum_{j=1}^{d} \left( \mu_{b,j}^2+\exp(v_{b,j}) -1-v_{b,j} \right) \right] }
```

---
## 11. Extension to Beta-VAE

Beta-VAE introduces a weighting coefficient that controls the contribution of KL regularization.

The objective is:

```math
\boxed{ \mathcal{L}_{\beta} = \mathcal{L}_{recon} + \beta\mathcal{L}_{KL} }
```

The complete batch-level objective is:

```math
\boxed{ \widehat{\mathcal{L}}_{\beta}^{batch} = \frac{1}{B} \sum_{b=1}^{B} \left[ \sum_{i=1}^{784} \ell(a_{b,i},x_{b,i}) + \frac{\beta}{2} \sum_{j=1}^{d} \left( \mu_{b,j}^2+\exp(v_{b,j}) -1-v_{b,j} \right) \right] }
```

### 11.1 Standard VAE

When:

```math
\beta=1
```

The objective becomes:

```math
\mathcal{L}_{\beta=1} = \mathcal{L}_{recon} + \mathcal{L}_{KL}
```

Therefore:

```math
\boxed{ \mathcal{L}_{\beta=1} = -\mathcal{L}_{ELBO} }
```

### 11.2 Increased KL Regularization

When:

```math
\beta>1
```

The objective places greater emphasis on matching the approximate posterior to the prior.

This encourages stronger regularization of the latent space and may affect reconstruction quality.

### 11.3 Reduced KL Regularization

When:

```math
0<\beta<1
```

The KL term has a smaller contribution to the total objective.

This weakens the regularization imposed on the latent distribution.

### 11.4 KL-Off Objective

When:

```math
\beta=0
```

The objective reduces to:

```math
\boxed{ \mathcal{L}_{\beta=0} = \mathcal{L}_{recon} }
```

This removes explicit KL regularization from the training objective.

The stochastic encoder may still be present, so this configuration is not necessarily equivalent to a deterministic autoencoder.



Without the KL penalty, the encoder is free to make $`\sigma`$ very small and to place the means far from the origin. The decoder only learns the regions of latent space that the encoder uses, so samples $`z\sim\mathcal{N}(0,I)`$ may fall where it was never trained. Reconstructions can then be good while prior samples are poor.

Note also that for $`\beta\geq1`$, $`-\mathcal{L}_\beta`$ is still a lower bound on the log-likelihood because the KL term is non-negative. For $`\beta<1`$ this is not guaranteed.



## References

- Kingma, D. P., & Welling, M. (2013). Auto-Encoding Variational Bayes.
- Doersch, C. (2016). Tutorial on Variational Autoencoders.
- Higgins, I., et al. (2017). β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. ICLR.

