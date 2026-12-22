# Maximum Likelihood Estimation via Expectation-Maximization Algorithm in Orthogonal Factor Model

Leatuyr Bertyk

## Abstract {#sec-abstract}

This technical report presents a self mathematical treatment of the classical Orthogonal Factor Model and its Maximum Likelihood Estimation via the Expectation-Maximization algorithm. Starting from the generative assumptions and covariance decomposition, we establish rotational indeterminacy, contrast the Principal Component extraction method with Maximum Likelihood Estimation, and provide complete proofs of the E-step posterior moments, the Woodbury matrix reformulation, the M-step closed-form updates via matrix calculus, and monotonic ascent of the observed-data log-likelihood. The exposition then develops orthogonal Varimax rotation, Thomson and Bartlett factor scoring estimators, Bartlett-corrected likelihood ratio testing for selecting the latent dimension, and a structural comparison with Principal Component Analysis.

## 1. Mathematical foundation of the Orthogonal Factor Model {#sec-foundation}

In psychometrics, economics, genomics, and statistical machine learning, high-dimensional datasets frequently exhibit strong pairwise correlations because multiple observed indicators measure a smaller set of underlying latent constructs. **Factor Analysis** formalizes this hypothesis through a linear-Gaussian generative model that partitions the variance of each observed variable into a component shared with other variables and a component unique to that variable.

**Definition 1 (Orthogonal Factor Model).** Let $\mathbf{x} = (X_1, X_2, \dots, X_p)^\top \in \mathbb{R}^p$ be a random vector of $p$ observed variables with finite mean vector $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}] \in \mathbb{R}^p$ and positive definite covariance matrix $\boldsymbol{\Sigma} = \mathrm{Cov}(\mathbf{x}) \in \mathbb{R}^{p \times p}$. For a positive integer $m < p$, the $m$-factor **Orthogonal Factor Model** posits that

$$
\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{f} + \boldsymbol{\varepsilon},
$$

or equivalently, for each coordinate $i \in \{1, \dots, p\}$,

$$
X_i - \mu_i = \sum_{j=1}^{m} \ell_{ij} F_j + \varepsilon_i,
$$

where:

- $\mathbf{f} = (F_1, \dots, F_m)^\top \in \mathbb{R}^m$ is the unobservable vector of **common factors**.
- $\mathbf{L} = [\ell_{ij}] \in \mathbb{R}^{p \times m}$ is the deterministic **factor loading matrix**, whose entry $\ell_{ij}$ quantifies the linear effect of factor $F_j$ on variable $X_i$.
- $\boldsymbol{\varepsilon} = (\varepsilon_1, \dots, \varepsilon_p)^\top \in \mathbb{R}^p$ is the unobservable vector of **specific factors**, capturing both variable-specific signal and measurement error.

The model is governed by three second-order assumptions:

1. Standardized, uncorrelated common factors: $\mathbb{E}[\mathbf{f}] = \mathbf{0}_m$ and $\mathrm{Cov}(\mathbf{f}) = \mathbf{I}_m$.
2. Zero-mean, uncorrelated specific errors: $\mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}_p$ and $\mathrm{Cov}(\boldsymbol{\varepsilon}) = \boldsymbol{\Psi} = \mathrm{diag}(\psi_1, \dots, \psi_p)$ with strictly positive **specific variances** $\psi_i = \mathrm{Var}(\varepsilon_i) > 0$ for all $i = 1, \dots, p$.
3. Uncorrelatedness of common and specific factors: $\mathrm{Cov}(\boldsymbol{\varepsilon}, \mathbf{f}) = \mathbb{E}[\boldsymbol{\varepsilon}\mathbf{f}^\top] = \mathbf{0}_{p \times m}$.

Under the parametric Gaussian specification required for Maximum Likelihood Estimation in [Section 3](#sec-estimation) and [Section 4](#sec-em-algorithm), Assumptions 1--3 are strengthened to joint normality and mutual independence:

$$
\mathbf{f} \sim \mathcal{N}_m(\mathbf{0}_m, \mathbf{I}_m), \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}_p(\mathbf{0}_p, \boldsymbol{\Psi}), \qquad \mathbf{f} \perp\mkern-9mu\perp \boldsymbol{\varepsilon}.
$$

## 2. Structural properties and Rotational indeterminacy {#sec-properties}

The defining structural consequences of Assumptions 1-3 concern the decomposition of $\boldsymbol{\Sigma}$ and the geometric equivalence class of loading matrices.

**Proposition 1 (Covariance Decomposition and Cross-Covariance).** Under Definition 1 and Assumptions 1-3, the population covariance matrix $\boldsymbol{\Sigma} = \mathrm{Cov}(\mathbf{x})$ and cross-covariance $\mathrm{Cov}(\mathbf{x}, \mathbf{f})$ satisfy:

$$
\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi}, \qquad \mathrm{Cov}(\mathbf{x}, \mathbf{f}) = \mathbf{L}.
$$

In particular, for every $i, r \in \{1, \dots, p\}$:

$$
\mathrm{Var}(X_i) = \underbrace{\sum_{j=1}^{m} \ell_{ij}^2}_{h_i^2} + \psi_i, \qquad \mathrm{Cov}(X_i, X_r) = \sum_{j=1}^{m} \ell_{ij}\ell_{rj} \quad (i \neq r).
$$

**Proof.** Expanding the definition of covariance on $\mathbf{x} - \boldsymbol{\mu} = \mathbf{L}\mathbf{f} + \boldsymbol{\varepsilon}$ yields

$$
\begin{aligned}
\boldsymbol{\Sigma} &= \mathbb{E}\left[(\mathbf{L}\mathbf{f} + \boldsymbol{\varepsilon})(\mathbf{L}\mathbf{f} + \boldsymbol{\varepsilon})^\top\right] \\
&= \mathbf{L}\,\mathbb{E}[\mathbf{f}\mathbf{f}^\top]\,\mathbf{L}^\top + \mathbf{L}\,\mathbb{E}[\mathbf{f}\boldsymbol{\varepsilon}^\top] + \mathbb{E}[\boldsymbol{\varepsilon}\mathbf{f}^\top]\,\mathbf{L}^\top + \mathbb{E}[\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^\top].
\end{aligned}
$$

Applying $\mathbb{E}[\mathbf{f}\mathbf{f}^\top] = \mathbf{I}_m$, $\mathbb{E}[\boldsymbol{\varepsilon}\mathbf{f}^\top] = \mathbf{0}_{p \times m}$, and $\mathbb{E}[\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^\top] = \boldsymbol{\Psi}$ gives $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi}$. Extracting the $(i, i)$ diagonal entry and the $(i, r)$ off-diagonal entry ($i \neq r$) produces the scalar identities, since $\boldsymbol{\Psi}$ is diagonal. Finally,

$$
\mathrm{Cov}(\mathbf{x}, \mathbf{f}) = \mathbb{E}\left[(\mathbf{L}\mathbf{f} + \boldsymbol{\varepsilon})\mathbf{f}^\top\right] = \mathbf{L}\,\mathbb{E}[\mathbf{f}\mathbf{f}^\top] + \mathbb{E}[\boldsymbol{\varepsilon}\mathbf{f}^\top] = \mathbf{L}.
$$

The quantity $h_i^2 = \sum_{j=1}^{m} \ell_{ij}^2$ is called the **communality** of variable $X_i$; it represents the portion of $\mathrm{Var}(X_i)$ explained jointly by the $m$ common factors, whereas $\psi_i$ is the **uniqueness** (or specific variance). Because $\psi_i > 0$ and $\mathbf{L}\mathbf{L}^\top \succeq \mathbf{0}$, $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi}$ is strictly positive definite for any $\mathbf{L} \in \mathbb{R}^{p \times m}$.

**Proposition 2 (Rotational indeterminacy).** Let $\mathcal{O}(m) = \{\mathbf{T} \in \mathbb{R}^{m \times m} : \mathbf{T}\mathbf{T}^\top = \mathbf{T}^\top\mathbf{T} = \mathbf{I}_m\}$ denote the orthogonal group of order $m$. For any $\mathbf{T} \in \mathcal{O}(m)$, define $\mathbf{L}^{\ast} = \mathbf{L}\mathbf{T}$ and $\mathbf{f}^{\ast} = \mathbf{T}^\top\mathbf{f}$. Then $(\mathbf{L}^{\ast}, \mathbf{f}^{\ast}, \boldsymbol{\Psi})$ satisfies Assumptions 1-3, generates the identical observation vector $\mathbf{x}$, induces the identical covariance matrix $\boldsymbol{\Sigma}$, and preserves every communality $h_i^2$.

**Proof.** Directly, $\mathbf{L}^{\ast}\mathbf{f}^{\ast} = \mathbf{L}(\mathbf{T}\mathbf{T}^\top)\mathbf{f} = \mathbf{L}\mathbf{f}$, so $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}^{\ast}\mathbf{f}^{\ast} + \boldsymbol{\varepsilon}$. Moreover, $\mathbb{E}[\mathbf{f}^{\ast}] = \mathbf{T}^\top\mathbb{E}[\mathbf{f}] = \mathbf{0}_m$, $\mathrm{Cov}(\mathbf{f}^{\ast}) = \mathbf{T}^\top\mathbf{I}_m\mathbf{T} = \mathbf{I}_m$, and $\mathrm{Cov}(\boldsymbol{\varepsilon}, \mathbf{f}^{\ast}) = \mathrm{Cov}(\boldsymbol{\varepsilon}, \mathbf{f})\mathbf{T} = \mathbf{0}_{p \times m}$. The covariance identity evaluates to

$$
\mathbf{L}^*(\mathbf{L}^*)^\top + \boldsymbol{\Psi} = \mathbf{L}(\mathbf{T}\mathbf{T}^\top)\mathbf{L}^\top + \boldsymbol{\Psi} = \mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi} = \boldsymbol{\Sigma},
$$

whose diagonal entries confirm that $(h_i^{\ast})^2 = (\mathbf{L}^{\ast}(\mathbf{L}^{\ast})^\top)_{ii} = (\mathbf{L}\mathbf{L}^\top)_{ii} = h_i^2$.

When $m > 1$, Proposition 2 implies that the factor loading matrix $\mathbf{L}$ is identified only up to right-multiplication by an orthogonal matrix $\mathbf{T} \in \mathcal{O}(m)$, corresponding to $\frac{1}{2}m(m - 1)$ free rotational degrees of freedom. Rather than a deficiency, this invariance enables post-estimation rotation ([Section 5](#sec-rotation)) to obtain an interpretable coordinate basis in latent space without degrading the statistical fit to the data.

## 3. Parameter estimation {#sec-estimation}

Suppose we observe $n$ independent and identically distributed realizations $\mathbf{x}_1, \dots, \mathbf{x}_n \in \mathbb{R}^p$ drawn from the Orthogonal Factor Model. Let the sample mean, centered observations, and maximum-likelihood sample covariance matrix be

$$
\bar{\mathbf{x}} = \frac{1}{n}\sum_{k=1}^{n} \mathbf{x}_k, \qquad \tilde{\mathbf{x}}_k = \mathbf{x}_k - \bar{\mathbf{x}}, \qquad \mathbf{S}_n = \frac{1}{n}\sum_{k=1}^{n} \tilde{\mathbf{x}}_k \tilde{\mathbf{x}}_k^\top.
$$

Estimation seeks $(\hat{\mathbf{L}}, \hat{\boldsymbol{\Psi}})$ such that the structured covariance $\hat{\boldsymbol{\Sigma}} = \hat{\mathbf{L}}\hat{\mathbf{L}}^\top + \hat{\boldsymbol{\Psi}}$ approximates $\mathbf{S}_n$.

### 3.1 Principal component extraction {#sec-pc-method}

Because $\mathbf{S}_n$ is symmetric positive semidefinite, the spectral theorem yields eigenvalues $\hat{\lambda}_1 \ge \hat{\lambda}_2 \ge \dots \ge \hat{\lambda}_p \ge 0$ and associated orthonormal eigenvectors $\hat{\mathbf{e}}_1, \dots, \hat{\mathbf{e}}_p \in \mathbb{R}^p$ such that

$$
\mathbf{S}_n = \sum_{j=1}^{p} \hat{\lambda}_j \hat{\mathbf{e}}_j \hat{\mathbf{e}}_j^\top = \sum_{j=1}^{p} \left(\sqrt{\hat{\lambda}_j}\,\hat{\mathbf{e}}_j\right)\left(\sqrt{\hat{\lambda}_j}\,\hat{\mathbf{e}}_j\right)^\top.
$$

Truncating the spectral expansion to the leading $m$ eigenpairs defines the closed-form **Principal Component factor estimator**:

$$
\hat{\mathbf{L}}_{\mathrm{PC}} = \begin{bmatrix} \sqrt{\hat{\lambda}_1}\,\hat{\mathbf{e}}_1 & \sqrt{\hat{\lambda}_2}\,\hat{\mathbf{e}}_2 & \cdots & \sqrt{\hat{\lambda}_m}\,\hat{\mathbf{e}}_m \end{bmatrix}, \qquad \hat{\psi}_i^{\mathrm{PC}} = s_{ii} - \sum_{j=1}^{m} (\hat{\ell}_{ij}^{\mathrm{PC}})^2.
$$

By the Eckart-Young-Mirsky theorem, $\hat{\mathbf{L}}_{\mathrm{PC}}\hat{\mathbf{L}}_{\mathrm{PC}}^\top$ minimizes the Frobenius discrepancy $\|\mathbf{S}_n - \mathbf{L}\mathbf{L}^\top\|_F$ over all rank-$m$ positive semidefinite matrices, ignoring $\boldsymbol{\Psi}$ during the extraction of $\mathbf{L}$ and absorbing the remaining diagonal variance into $\hat{\boldsymbol{\Psi}}_{\mathrm{PC}}$. While computationally inexpensive and useful as an initializer for iterative algorithms, this method does not account for heterogeneous specific variances and is not scale-invariant: rescaling variable $X_i$ by a constant $d_i > 0$ alters the eigenstructure of $\mathbf{S}_n$ nonlinearly, shifting the estimated factor subspace toward high-variance coordinates.

### 3.2 Maximum likelihood estimation {#sec-mle}

Under the Gaussian specification $\mathbf{x}_k \overset{\mathrm{i.i.d.}}{\sim} \mathcal{N}_p(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ with $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi}$ and $\boldsymbol{\Psi} = \mathrm{diag}(\psi_1, \dots, \psi_p) \succ \mathbf{0}$, the observed-data log-likelihood is

$$
\ell(\boldsymbol{\mu}, \mathbf{L}, \boldsymbol{\Psi}) = -\frac{np}{2}\ln(2\pi) - \frac{n}{2}\ln|\boldsymbol{\Sigma}| - \frac{1}{2}\sum_{k=1}^{n} (\mathbf{x}_k - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x}_k - \boldsymbol{\mu}).
$$

**Proposition 3 (Profiled log-likelihood and Scale equivariance of MLE).** For any positive definite $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi}$, the log-likelihood $\ell(\boldsymbol{\mu}, \mathbf{L}, \boldsymbol{\Psi})$ is uniquely maximized over $\boldsymbol{\mu} \in \mathbb{R}^p$ at $\hat{\boldsymbol{\mu}} = \bar{\mathbf{x}}$, yielding the profiled log-likelihood

$$
\ell(\mathbf{L}, \boldsymbol{\Psi}) = -\frac{np}{2}\ln(2\pi) - \frac{n}{2}\left(\ln|\boldsymbol{\Sigma}| + \mathrm{tr}\left(\boldsymbol{\Sigma}^{-1}\mathbf{S}_n\right)\right).
$$

Furthermore, if the observations are rescaled by an invertible diagonal matrix $\mathbf{D} = \mathrm{diag}(d_1, \dots, d_p)$ with $d_i > 0$ so that $\mathbf{x}_k' = \mathbf{D}\mathbf{x}_k$, then $(\hat{\mathbf{L}}, \hat{\boldsymbol{\Psi}})$ maximizes $\ell$ on $\{\mathbf{x}_k\}$ if and only if $(\mathbf{D}\hat{\mathbf{L}}, \mathbf{D}^2\hat{\boldsymbol{\Psi}})$ maximizes $\ell$ on $\{\mathbf{x}_k'\}$.

**Proof.** Adding and subtracting $\bar{\mathbf{x}}$ in the quadratic form gives

$$
\sum_{k=1}^{n} (\mathbf{x}_k - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x}_k - \boldsymbol{\mu}) = \sum_{k=1}^{n} \tilde{\mathbf{x}}_k^\top \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{x}}_k + n(\bar{\mathbf{x}} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\bar{\mathbf{x}} - \boldsymbol{\mu}),
$$

because $\sum_{k=1}^{n} \tilde{\mathbf{x}}_k = \mathbf{0}_p$. Since $\boldsymbol{\Sigma}^{-1} \succ \mathbf{0}$, the second term is nonnegative and vanishes uniquely at $\hat{\boldsymbol{\mu}} = \bar{\mathbf{x}}$. Using the scalar trace identity $\tilde{\mathbf{x}}_k^\top \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{x}}_k = \mathrm{tr}(\boldsymbol{\Sigma}^{-1}\tilde{\mathbf{x}}_k\tilde{\mathbf{x}}_k^\top)$ and linearity of trace yields

$$
\sum_{k=1}^{n} \tilde{\mathbf{x}}_k^\top \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{x}}_k = \mathrm{tr}\left(\boldsymbol{\Sigma}^{-1} \sum_{k=1}^{n} \tilde{\mathbf{x}}_k \tilde{\mathbf{x}}_k^\top\right) = n\mathrm{tr}\left(\boldsymbol{\Sigma}^{-1}\mathbf{S}_n\right),
$$

establishing the profiled log-likelihood. For scale equivariance, the rescaled sample covariance is $\mathbf{S}_n' = \mathbf{D}\mathbf{S}_n\mathbf{D}$. Writing $\boldsymbol{\Sigma}' = \mathbf{L}'(\mathbf{L}')^\top + \boldsymbol{\Psi}'$ with $\mathbf{L}' = \mathbf{D}\mathbf{L}$ and $\boldsymbol{\Psi}' = \mathbf{D}\boldsymbol{\Psi}\mathbf{D} = \mathbf{D}^2\boldsymbol{\Psi}$, we have $\boldsymbol{\Sigma}' = \mathbf{D}\boldsymbol{\Sigma}\mathbf{D}$, whence

$$
\ln|\boldsymbol{\Sigma}'| = \ln|\boldsymbol{\Sigma}| + 2\ln|\mathbf{D}|, \qquad \mathrm{tr}\left((\boldsymbol{\Sigma}')^{-1}\mathbf{S}_n'\right) = \mathrm{tr}\left(\mathbf{D}^{-1}\boldsymbol{\Sigma}^{-1}\mathbf{D}^{-1}\mathbf{D}\mathbf{S}_n\mathbf{D}\right) = \mathrm{tr}\left(\boldsymbol{\Sigma}^{-1}\mathbf{S}_n\right).
$$

Thus $\ell'(\mathbf{D}\mathbf{L}, \mathbf{D}^2\boldsymbol{\Psi}) = \ell(\mathbf{L}, \boldsymbol{\Psi}) - n\ln|\mathbf{D}|$. Because $n\ln|\mathbf{D}|$ is constant with respect to $(\mathbf{L}, \boldsymbol{\Psi})$, the bijection $(\mathbf{L}, \boldsymbol{\Psi}) \mapsto (\mathbf{D}\mathbf{L}, \mathbf{D}^2\boldsymbol{\Psi})$ preserves all global and local maximizers.

Maximizing $\ell(\mathbf{L}, \boldsymbol{\Psi})$ directly has no closed-form solution because $\mathbf{L}$ and $\boldsymbol{\Psi}$ couple nonlinearly through $\ln|\mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi}|$ and $(\mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi})^{-1}$. Treating the unobserved factors $\{\mathbf{f}_k\}_{k=1}^{n}$ as missing data decouples these parameters and admits an exact, closed-form Expectation-Maximization algorithm.

## 4. The Expectation-Maximization algorithm for Factor Analysis {#sec-em-algorithm}

Let $\boldsymbol{\theta} = (\mathbf{L}, \boldsymbol{\Psi})$ denote the parameter pair with domain $\Theta = \mathbb{R}^{p \times m} \times \{\mathrm{diag}(\psi_1, \dots, \psi_p) : \psi_i > 0\}$, and let $\tilde{\mathbf{X}} = \{\tilde{\mathbf{x}}_k\}_{k=1}^{n}$ and $\mathbf{F} = \{\mathbf{f}_k\}_{k=1}^{n}$ denote the centered observations and latent factors, respectively.

### 4.1 Complete-data log-likelihood {#sec-complete-likelihood}

Under the Gaussian generative model with $\hat{\boldsymbol{\mu}} = \bar{\mathbf{x}}$, each pair $(\tilde{\mathbf{x}}_k, \mathbf{f}_k)$ satisfies

$$
\mathbf{f}_k \sim \mathcal{N}_m(\mathbf{0}_m, \mathbf{I}_m), \qquad \tilde{\mathbf{x}}_k \mid \mathbf{f}_k \sim \mathcal{N}_p(\mathbf{L}\mathbf{f}_k, \boldsymbol{\Psi}).
$$

By conditional factorization of the joint density $p(\tilde{\mathbf{x}}_k, \mathbf{f}_k \mid \boldsymbol{\theta}) = p(\tilde{\mathbf{x}}_k \mid \mathbf{f}_k; \boldsymbol{\theta})\,p(\mathbf{f}_k)$, the **complete-data log-likelihood** is

$$
\begin{aligned}
\ell_c(\mathbf{L}, \boldsymbol{\Psi}) &= \sum_{k=1}^{n} \ln p(\tilde{\mathbf{x}}_k, \mathbf{f}_k \mid \mathbf{L}, \boldsymbol{\Psi}) \\
&= \sum_{k=1}^{n} \ln p(\tilde{\mathbf{x}}_k \mid \mathbf{f}_k; \mathbf{L}, \boldsymbol{\Psi}) + \sum_{k=1}^{n} \ln p(\mathbf{f}_k) \\
&= -\frac{n}{2}\ln|\boldsymbol{\Psi}| - \frac{1}{2}\sum_{k=1}^{n} (\tilde{\mathbf{x}}_k - \mathbf{L}\mathbf{f}_k)^\top \boldsymbol{\Psi}^{-1} (\tilde{\mathbf{x}}_k - \mathbf{L}\mathbf{f}_k) + C(\mathbf{F}),
\end{aligned}
$$

where

$$
C(\mathbf{F}) = -\frac{n(p + m)}{2}\ln(2\pi) - \frac{1}{2}\sum_{k=1}^{n} \mathbf{f}_k^\top \mathbf{f}_k
$$

does not depend on $\mathbf{L}$ or $\boldsymbol{\Psi}$. Note that $\ell_c(\mathbf{L}, \boldsymbol{\Psi})$ is strictly concave in $\mathbf{L}$ for fixed $\boldsymbol{\Psi}$ and separable across the diagonal entries $\psi_1, \dots, \psi_p$ for fixed $\mathbf{L}$.

### 4.2 Derivation of the E-Step {#sec-e-step}

At iteration $t$ with current parameter iterate $\boldsymbol{\theta}^{(t)} = (\mathbf{L}^{(t)}, \boldsymbol{\Psi}^{(t)})$, the E-step constructs the expected complete-data log-likelihood

$$
Q(\mathbf{L}, \boldsymbol{\Psi} \mid \boldsymbol{\theta}^{(t)}) = \mathbb{E}_{\mathbf{F} \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t)}}\left[\ell_c(\mathbf{L}, \boldsymbol{\Psi})\right].
$$

We first prove the standard Gaussian conditioning identity from which the posterior distribution of $\mathbf{f}_k \mid \tilde{\mathbf{x}}_k$ follows immediately.

**Lemma 1 (Conditional distribution of partitioned multivariate Gaussians).** Suppose $\mathbf{z} = (\mathbf{z}_1^\top, \mathbf{z}_2^\top)^\top \in \mathbb{R}^{p + m}$ follows a zero-mean multivariate normal distribution

$$
\begin{pmatrix} \mathbf{z}_1 \\ \mathbf{z}_2 \end{pmatrix} \sim \mathcal{N}_{p+m}\left( \begin{pmatrix} \mathbf{0}_p \\ \mathbf{0}_m \end{pmatrix}, \begin{pmatrix} \boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22} \end{pmatrix} \right),
$$

with $\boldsymbol{\Sigma}_{11} \succ \mathbf{0}$ and $\boldsymbol{\Sigma}_{21} = \boldsymbol{\Sigma}_{12}^\top$. Then

$$
\mathbf{z}_2 \mid \mathbf{z}_1 \sim \mathcal{N}_m\left(\boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\mathbf{z}_1,\ \boldsymbol{\Sigma}_{22} - \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\boldsymbol{\Sigma}_{12}\right).
$$

**Proof.** Define the auxiliary random vector $\mathbf{w} = \mathbf{z}_2 - \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\mathbf{z}_1$. Because $(\mathbf{z}_1, \mathbf{w})$ is a linear transformation of the jointly Gaussian vector $(\mathbf{z}_1, \mathbf{z}_2)$, the pair $(\mathbf{z}_1, \mathbf{w})$ is jointly Gaussian with zero mean. Its cross-covariance vanishes:

$$
\mathrm{Cov}(\mathbf{w}, \mathbf{z}_1) = \mathrm{Cov}(\mathbf{z}_2, \mathbf{z}_1) - \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\mathrm{Cov}(\mathbf{z}_1, \mathbf{z}_1) = \boldsymbol{\Sigma}_{21} - \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\boldsymbol{\Sigma}_{11} = \mathbf{0}_{m \times p}.
$$

For jointly Gaussian random vectors, zero cross-covariance implies statistical independence ($\mathbf{w} \perp\mkern-9mu\perp \mathbf{z}_1$). The marginal covariance of $\mathbf{w}$ is

$$
\begin{aligned}
\mathrm{Cov}(\mathbf{w}) &= \boldsymbol{\Sigma}_{22} - \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\boldsymbol{\Sigma}_{12} - \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\boldsymbol{\Sigma}_{12} + \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\boldsymbol{\Sigma}_{11}\boldsymbol{\Sigma}_{11}^{-1}\boldsymbol{\Sigma}_{12} \\
&= \boldsymbol{\Sigma}_{22} - \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\boldsymbol{\Sigma}_{12}.
\end{aligned}
$$

Since $\mathbf{z}_2 = \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\mathbf{z}_1 + \mathbf{w}$ and $\mathbf{w}$ is independent of $\mathbf{z}_1$, conditioning on $\mathbf{z}_1$ simply shifts the mean of $\mathbf{w}$ by the deterministic vector $\boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\mathbf{z}_1$, proving the claim.

We now derive the exact E-step moments and their numerically stable Woodbury formulation.

**Theorem 1 (Exact E-Step posterior moments and surrogate objective).** Let $\boldsymbol{\theta}^{(t)} = (\mathbf{L}^{(t)}, \boldsymbol{\Psi}^{(t)}) \in \Theta$ and set $\boldsymbol{\Sigma}^{(t)} = \mathbf{L}^{(t)}(\mathbf{L}^{(t)})^\top + \boldsymbol{\Psi}^{(t)}$. For each observation $k \in \{1, \dots, n\}$, define

$$
\boldsymbol{\beta}^{(t)} = (\mathbf{L}^{(t)})^\top (\boldsymbol{\Sigma}^{(t)})^{-1}, \qquad \mathbf{V}^{(t)} = \mathbf{I}_m - \boldsymbol{\beta}^{(t)}\mathbf{L}^{(t)}.
$$

Then:

1. The posterior distribution of $\mathbf{f}_k$ given $\tilde{\mathbf{x}}_k$ under $\boldsymbol{\theta}^{(t)}$ is Gaussian:

$$
\mathbf{f}_k \mid \tilde{\mathbf{x}}_k; \boldsymbol{\theta}^{(t)} \sim \mathcal{N}_m\left(\mathbf{m}_k^{(t)}, \mathbf{V}^{(t)}\right), \qquad \mathbf{m}_k^{(t)} = \mathbb{E}[\mathbf{f}_k \mid \tilde{\mathbf{x}}_k; \boldsymbol{\theta}^{(t)}] = \boldsymbol{\beta}^{(t)}\tilde{\mathbf{x}}_k.
$$

2. The posterior second moment matrix is

$$
\mathbf{M}_k^{(t)} = \mathbb{E}\left[\mathbf{f}_k \mathbf{f}_k^\top \mid \tilde{\mathbf{x}}_k; \boldsymbol{\theta}^{(t)}\right] = \mathbf{V}^{(t)} + \mathbf{m}_k^{(t)}(\mathbf{m}_k^{(t)})^\top.
$$

3. Equivalently, via the Woodbury matrix identity,

$$
\mathbf{V}^{(t)} = \left(\mathbf{I}_m + (\mathbf{L}^{(t)})^\top (\boldsymbol{\Psi}^{(t)})^{-1} \mathbf{L}^{(t)}\right)^{-1} \succ \mathbf{0}, \qquad \boldsymbol{\beta}^{(t)} = \mathbf{V}^{(t)} (\mathbf{L}^{(t)})^\top (\boldsymbol{\Psi}^{(t)})^{-1}.
$$

4. Up to an additive constant independent of $(\mathbf{L}, \boldsymbol{\Psi})$, the E-step surrogate objective is

$$
\begin{aligned}
Q(\mathbf{L}, \boldsymbol{\Psi} \mid \boldsymbol{\theta}^{(t)}) &= -\frac{n}{2}\ln|\boldsymbol{\Psi}| - \frac{1}{2}\sum_{k=1}^{n}\left[\tilde{\mathbf{x}}_k^\top \boldsymbol{\Psi}^{-1} \tilde{\mathbf{x}}_k - 2\tilde{\mathbf{x}}_k^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\mathbf{m}_k^{(t)} + \mathrm{tr}\left(\mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\,\mathbf{M}_k^{(t)}\right)\right] + \text{const.}
\end{aligned}
$$

**Proof.** Drop the superscript $(t)$ temporarily for readability. Under the Gaussian generative model, $\tilde{\mathbf{x}}_k = \mathbf{L}\mathbf{f}_k + \boldsymbol{\varepsilon}_k$ with $\mathbf{f}_k \sim \mathcal{N}_m(\mathbf{0}_m, \mathbf{I}_m)$ independent of $\boldsymbol{\varepsilon}_k \sim \mathcal{N}_p(\mathbf{0}_p, \boldsymbol{\Psi})$. Because $(\tilde{\mathbf{x}}_k, \mathbf{f}_k)$ is a linear image of the jointly Gaussian vector $(\mathbf{f}_k, \boldsymbol{\varepsilon}_k)$, it is jointly Gaussian. By Proposition 1, $\mathrm{Cov}(\tilde{\mathbf{x}}_k) = \mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi} = \boldsymbol{\Sigma}$, $\mathrm{Cov}(\mathbf{f}_k) = \mathbf{I}_m$, and $\mathrm{Cov}(\tilde{\mathbf{x}}_k, \mathbf{f}_k) = \mathbf{L}$, so

$$
\begin{pmatrix} \tilde{\mathbf{x}}_k \\ \mathbf{f}_k \end{pmatrix} \sim \mathcal{N}_{p+m}\left( \begin{pmatrix} \mathbf{0}_p \\ \mathbf{0}_m \end{pmatrix}, \begin{pmatrix} \boldsymbol{\Sigma} & \mathbf{L} \\ \mathbf{L}^\top & \mathbf{I}_m \end{pmatrix} \right).
$$

Applying Lemma 1 with $\mathbf{z}_1 = \tilde{\mathbf{x}}_k$, $\mathbf{z}_2 = \mathbf{f}_k$, $\boldsymbol{\Sigma}_{11} = \boldsymbol{\Sigma}$, $\boldsymbol{\Sigma}_{12} = \mathbf{L}$, $\boldsymbol{\Sigma}_{21} = \mathbf{L}^\top$, and $\boldsymbol{\Sigma}_{22} = \mathbf{I}_m$ immediately yields Claim 1:

$$
\mathbf{f}_k \mid \tilde{\mathbf{x}}_k \sim \mathcal{N}_m\left(\mathbf{L}^\top \boldsymbol{\Sigma}^{-1}\tilde{\mathbf{x}}_k,\ \mathbf{I}_m - \mathbf{L}^\top \boldsymbol{\Sigma}^{-1}\mathbf{L}\right) = \mathcal{N}_m\left(\boldsymbol{\beta}\tilde{\mathbf{x}}_k,\ \mathbf{V}\right).
$$

For Claim 2, the matrix identity $\mathrm{Cov}(\mathbf{u}) = \mathbb{E}[\mathbf{u}\mathbf{u}^\top] - \mathbb{E}[\mathbf{u}]\mathbb{E}[\mathbf{u}]^\top$ applied to the posterior law of $\mathbf{f}_k \mid \tilde{\mathbf{x}}_k$ gives $\mathbf{M}_k = \mathrm{Cov}(\mathbf{f}_k \mid \tilde{\mathbf{x}}_k) + \mathbf{m}_k\mathbf{m}_k^\top = \mathbf{V} + \mathbf{m}_k\mathbf{m}_k^\top$.

For Claim 3, expand the product $\mathbf{L}^\top \boldsymbol{\Psi}^{-1} \boldsymbol{\Sigma}$ using $\boldsymbol{\Sigma} = \boldsymbol{\Psi} + \mathbf{L}\mathbf{L}^\top$:

$$
\mathbf{L}^\top \boldsymbol{\Psi}^{-1}\left(\boldsymbol{\Psi} + \mathbf{L}\mathbf{L}^\top\right) = \mathbf{L}^\top + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\mathbf{L}^\top = \left(\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\right)\mathbf{L}^\top.
$$

Because $\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L} \succeq \mathbf{I}_m \succ \mathbf{0}$ and $\boldsymbol{\Sigma} \succ \mathbf{0}$ are both invertible, left-multiplying by $(\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L})^{-1}$ and right-multiplying by $\boldsymbol{\Sigma}^{-1}$ yields the push-through identity

$$
\left(\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\right)^{-1}\mathbf{L}^\top \boldsymbol{\Psi}^{-1} = \mathbf{L}^\top \boldsymbol{\Sigma}^{-1} = \boldsymbol{\beta}.
$$

Substituting this expression for $\boldsymbol{\beta}$ into $\mathbf{V} = \mathbf{I}_m - \boldsymbol{\beta}\mathbf{L}$ gives

$$
\begin{aligned}
\mathbf{V} &= \mathbf{I}_m - \left(\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\right)^{-1}\mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L} \\
&= \left(\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\right)^{-1}\left[\left(\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\right) - \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\right] \\
&= \left(\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\right)^{-1} \succ \mathbf{0},
\end{aligned}
$$

which simultaneously establishes $\boldsymbol{\beta} = \mathbf{V}\mathbf{L}^\top\boldsymbol{\Psi}^{-1}$ and proves strict positive definiteness of $\mathbf{V}$.

For Claim 4, expand the quadratic term inside $\ell_c(\mathbf{L}, \boldsymbol{\Psi})$:

$$
(\tilde{\mathbf{x}}_k - \mathbf{L}\mathbf{f}_k)^\top \boldsymbol{\Psi}^{-1} (\tilde{\mathbf{x}}_k - \mathbf{L}\mathbf{f}_k) = \tilde{\mathbf{x}}_k^\top \boldsymbol{\Psi}^{-1} \tilde{\mathbf{x}}_k - 2\tilde{\mathbf{x}}_k^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\mathbf{f}_k + \mathrm{tr}\left(\mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\,\mathbf{f}_k\mathbf{f}_k^\top\right),
$$

using the cyclic property $\mathbf{f}_k^\top \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\mathbf{f}_k = \mathrm{tr}(\mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\,\mathbf{f}_k\mathbf{f}_k^\top)$. Taking conditional expectation $\mathbb{E}[\cdot \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t)}]$ and exploiting linearity of both expectation and trace replaces $\mathbf{f}_k$ by $\mathbf{m}_k^{(t)}$ and $\mathbf{f}_k\mathbf{f}_k^\top$ by $\mathbf{M}_k^{(t)}$, absorbing $\mathbb{E}[C(\mathbf{F}) \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t)}]$ into the additive constant.

From a computational standpoint, Claim 3 replaces the $p \times p$ matrix inversion $(\mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi})^{-1}$ of cost $O(p^3)$ with the $m \times m$ Cholesky factorization of $\mathbf{I}_m + \mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}$ of cost $O(pm^2 + m^3)$, while guaranteeing symmetry and positive definiteness of $\mathbf{V}^{(t)}$ in floating-point arithmetic.

### 4.3 Derivation of the M-Step {#sec-m-step}

The M-step maximizes $Q(\mathbf{L}, \boldsymbol{\Psi} \mid \boldsymbol{\theta}^{(t)})$ jointly over $\mathbf{L} \in \mathbb{R}^{p \times m}$ and diagonal $\boldsymbol{\Psi} = \mathrm{diag}(\psi_1, \dots, \psi_p) \succ \mathbf{0}$.

**Theorem 2 (Exact M-Step updates and sufficient-statistic reduction).** Define the aggregate posterior sufficient moments

$$
\mathbf{C}_{xf}^{(t)} = \frac{1}{n}\sum_{k=1}^{n} \tilde{\mathbf{x}}_k (\mathbf{m}_k^{(t)})^\top = \mathbf{S}_n (\boldsymbol{\beta}^{(t)})^\top, \qquad \mathbf{C}_{ff}^{(t)} = \frac{1}{n}\sum_{k=1}^{n} \mathbf{M}_k^{(t)} = \mathbf{V}^{(t)} + \boldsymbol{\beta}^{(t)}\mathbf{S}_n (\boldsymbol{\beta}^{(t)})^\top.
$$

Then $\mathbf{C}_{ff}^{(t)} \succ \mathbf{0}$ is strictly positive definite, and the unique maximizer $(\mathbf{L}^{(t+1)}, \boldsymbol{\Psi}^{(t+1)})$ of $Q(\mathbf{L}, \boldsymbol{\Psi} \mid \boldsymbol{\theta}^{(t)})$ (assuming an interior optimum with positive diagonal residual variances) is given in closed form by

$$
\mathbf{L}^{(t+1)} = \left(\sum_{k=1}^{n} \tilde{\mathbf{x}}_k (\mathbf{m}_k^{(t)})^\top\right)\left(\sum_{k=1}^{n} \mathbf{M}_k^{(t)}\right)^{-1} = \mathbf{C}_{xf}^{(t)}\left(\mathbf{C}_{ff}^{(t)}\right)^{-1},
$$

$$
\boldsymbol{\Psi}^{(t+1)} = \mathrm{diag}\left(\frac{1}{n}\sum_{k=1}^{n}\left(\tilde{\mathbf{x}}_k \tilde{\mathbf{x}}_k^\top - \mathbf{L}^{(t+1)}\mathbf{m}_k^{(t)}\tilde{\mathbf{x}}_k^\top\right)\right) = \mathrm{diag}\left(\mathbf{S}_n - \mathbf{L}^{(t+1)}\boldsymbol{\beta}^{(t)}\mathbf{S}_n\right).
$$

Moreover, every diagonal entry of $\boldsymbol{\Psi}^{(t+1)}$ is nonnegative.

**Proof.** We establish positive definiteness of $\mathbf{C}_{ff}^{(t)}$, differentiate $Q$ with respect to $\mathbf{L}$, differentiate $Q$ with respect to each $\psi_i$, simplify using the normal equation for $\mathbf{L}^{(t+1)}$, and verify nonnegativity.

_Step 1 (Invertibility of $\mathbf{C}_{ff}^{(t)}$)._ By Theorem 1, $\mathbf{V}^{(t)} \succ \mathbf{0}$, and $\boldsymbol{\beta}^{(t)}\mathbf{S}_n(\boldsymbol{\beta}^{(t)})^\top = \frac{1}{n}\sum_{k=1}^{n} \mathbf{m}_k^{(t)}(\mathbf{m}_k^{(t)})^\top \succeq \mathbf{0}$. The sum of a strictly positive definite matrix and a positive semidefinite matrix is strictly positive definite; therefore $\mathbf{C}_{ff}^{(t)} \succ \mathbf{0}$ and $(\mathbf{C}_{ff}^{(t)})^{-1}$ always exists.

_Step 2 (Exact update for $\mathbf{L}$)._ Rewriting the expression for $Q$ from Theorem 1 using $\mathbf{S}_n$, $\mathbf{C}_{xf}^{(t)}$, and $\mathbf{C}_{ff}^{(t)}$ yields

$$
Q(\mathbf{L}, \boldsymbol{\Psi} \mid \boldsymbol{\theta}^{(t)}) = -\frac{n}{2}\ln|\boldsymbol{\Psi}| - \frac{n}{2}\mathrm{tr}\left(\boldsymbol{\Psi}^{-1}\mathbf{S}_n\right) + n\mathrm{tr}\left(\boldsymbol{\Psi}^{-1}\mathbf{L}(\mathbf{C}_{xf}^{(t)})^\top\right) - \frac{n}{2}\mathrm{tr}\left(\mathbf{L}^\top \boldsymbol{\Psi}^{-1}\mathbf{L}\,\mathbf{C}_{ff}^{(t)}\right) + \text{const.}
$$

Recall the standard matrix calculus identities for any compatible matrices $\mathbf{A}$ and symmetric $\mathbf{B}, \mathbf{C}$:

$$
\frac{\partial}{\partial \mathbf{L}}\mathrm{tr}\left(\mathbf{A}^\top \mathbf{L}\right) = \mathbf{A}, \qquad \frac{\partial}{\partial \mathbf{L}}\mathrm{tr}\left(\mathbf{L}^\top \mathbf{B}\mathbf{L}\mathbf{C}\right) = 2\mathbf{B}\mathbf{L}\mathbf{C}.
$$

Since $\mathrm{tr}(\boldsymbol{\Psi}^{-1}\mathbf{L}(\mathbf{C}_{xf}^{(t)})^\top) = \mathrm{tr}((\mathbf{C}_{xf}^{(t)})^\top \boldsymbol{\Psi}^{-1}\mathbf{L}) = \mathrm{tr}((\boldsymbol{\Psi}^{-1}\mathbf{C}_{xf}^{(t)})^\top \mathbf{L})$ and both $\boldsymbol{\Psi}^{-1}$ and $\mathbf{C}_{ff}^{(t)}$ are symmetric, differentiating $Q$ with respect to $\mathbf{L}$ gives

$$
\frac{\partial Q}{\partial \mathbf{L}} = n\boldsymbol{\Psi}^{-1}\mathbf{C}_{xf}^{(t)} - n\boldsymbol{\Psi}^{-1}\mathbf{L}\mathbf{C}_{ff}^{(t)} = n\boldsymbol{\Psi}^{-1}\left(\mathbf{C}_{xf}^{(t)} - \mathbf{L}\mathbf{C}_{ff}^{(t)}\right).
$$

Setting $\frac{\partial Q}{\partial \mathbf{L}} = \mathbf{0}_{p \times m}$ and left-multiplying by $\frac{1}{n}\boldsymbol{\Psi}$ (which is invertible because $\psi_i > 0$ for all $i$) eliminates $\boldsymbol{\Psi}$ completely and yields the normal equation

$$
\mathbf{L}^{(t+1)}\mathbf{C}_{ff}^{(t)} = \mathbf{C}_{xf}^{(t)} \quad \Longleftrightarrow \quad \mathbf{L}^{(t+1)} = \mathbf{C}_{xf}^{(t)}\left(\mathbf{C}_{ff}^{(t)}\right)^{-1}.
$$

Because $\mathbf{L}^{(t+1)}$ is independent of $\boldsymbol{\Psi}$, and because the Hessian of $-Q$ with respect to $\mathrm{vec}(\mathbf{L})$ is $n(\mathbf{C}_{ff}^{(t)} \otimes \boldsymbol{\Psi}^{-1}) \succ \mathbf{0}$, $\mathbf{L}^{(t+1)}$ is the unique global maximizer of $Q(\mathbf{L}, \boldsymbol{\Psi} \mid \boldsymbol{\theta}^{(t)})$ over $\mathbf{L}$ for every $\boldsymbol{\Psi} \succ \mathbf{0}$.

_Step 3 (Exact update for $\boldsymbol{\Psi}$)._ Substituting $\mathbf{L} = \mathbf{L}^{(t+1)}$ into $Q$ and writing $\boldsymbol{\Psi} = \mathrm{diag}(\psi_1, \dots, \psi_p)$ separates $Q$ into $p$ independent scalar objectives, one per diagonal entry $\psi_i > 0$:

$$
Q(\mathbf{L}^{(t+1)}, \boldsymbol{\Psi} \mid \boldsymbol{\theta}^{(t)}) = -\frac{n}{2}\sum_{i=1}^{p}\left(\ln \psi_i + \frac{d_i}{\psi_i}\right) + \text{const.},
$$

where $d_i$ is the $i$-th diagonal entry of the symmetric matrix

$$
\mathbf{D}^{(t+1)} = \mathbf{S}_n - \mathbf{L}^{(t+1)}(\mathbf{C}_{xf}^{(t)})^\top - \mathbf{C}_{xf}^{(t)}(\mathbf{L}^{(t+1)})^\top + \mathbf{L}^{(t+1)}\mathbf{C}_{ff}^{(t)}(\mathbf{L}^{(t+1)})^\top.
$$

Differentiating with respect to $\psi_i$ yields

$$
\frac{\partial Q}{\partial \psi_i} = -\frac{n}{2}\left(\frac{1}{\psi_i} - \frac{d_i}{\psi_i^2}\right) = \frac{n(d_i - \psi_i)}{2\psi_i^2}.
$$

When $d_i > 0$, this derivative is strictly positive for $\psi_i \in (0, d_i)$, zero uniquely at $\psi_i^{(t+1)} = d_i$, and strictly negative for $\psi_i > d_i$, proving that $\psi_i^{(t+1)} = d_i$ is the unique global maximizer on $(0, \infty)$.

_Step 4 (Algebraic simplification via the normal equation)._ From Step 2, $\mathbf{L}^{(t+1)}\mathbf{C}_{ff}^{(t)} = \mathbf{C}_{xf}^{(t)}$. Right-multiplying both sides by $(\mathbf{L}^{(t+1)})^\top$ gives

$$
\mathbf{L}^{(t+1)}\mathbf{C}_{ff}^{(t)}(\mathbf{L}^{(t+1)})^\top = \mathbf{C}_{xf}^{(t)}(\mathbf{L}^{(t+1)})^\top.
$$

Substituting this identity into $\mathbf{D}^{(t+1)}$ cancels the last two terms identically:

$$
\mathbf{D}^{(t+1)} = \mathbf{S}_n - \mathbf{L}^{(t+1)}(\mathbf{C}_{xf}^{(t)})^\top = \mathbf{S}_n - \mathbf{L}^{(t+1)}\boldsymbol{\beta}^{(t)}\mathbf{S}_n.
$$

Extracting the diagonal yields

$$
\boldsymbol{\Psi}^{(t+1)} = \mathrm{diag}\left(\mathbf{S}_n - \mathbf{L}^{(t+1)}\boldsymbol{\beta}^{(t)}\mathbf{S}_n\right),
$$

whose $i$-th entry equals $(\mathbf{S}_n)_{ii} - \sum_{j=1}^{m} (\mathbf{L}^{(t+1)})_{ij}(\mathbf{C}_{xf}^{(t)})_{ij}$.

_Step 5 (Nonnegativity of $\psi_i^{(t+1)}$)._ Let $\boldsymbol{\ell}_i^{(t+1)\top}$ denote the $i$-th row of $\mathbf{L}^{(t+1)}$. Expanding the expected squared residual for coordinate $i$ produces

$$
\frac{1}{n}\sum_{k=1}^{n} \mathbb{E}\left[\left(\tilde{x}_{ki} - \boldsymbol{\ell}_i^{(t+1)\top}\mathbf{f}_k\right)^2 \,\middle|\, \tilde{\mathbf{x}}_k; \boldsymbol{\theta}^{(t)}\right] = (\mathbf{D}^{(t+1)})_{ii} = \psi_i^{(t+1)}.
$$

Since the integrand is a square of a real-valued random variable, every expectation in the average is nonnegative, so $\psi_i^{(t+1)} \ge 0$.

Two remarks clarify the structure and numerical behavior of Theorem 2:

- The loading update $\mathbf{L}^{(t+1)} = \mathbf{C}_{xf}^{(t)}(\mathbf{C}_{ff}^{(t)})^{-1}$ has the exact algebraic form of multivariate Ordinary Least Squares regressing $\tilde{\mathbf{X}}$ onto the unobserved factors $\mathbf{F}$, with the unobserved cross-product matrices replaced by their posterior expectations.
- Because the entire E-step and M-step depend on the dataset solely through $\mathbf{S}_n$, each EM iteration runs in $O(p^2 m + m^3)$ time, independent of the sample size $n$ once $\mathbf{S}_n$ is formed.
- Although $\psi_i^{(t+1)} \ge 0$ is guaranteed, finite-sample estimation can drive one or more specific variances toward the boundary $\psi_i \to 0^+$ (a **Heywood case**), making $\boldsymbol{\Psi}^{-1}$ ill-conditioned. In practice, a small positive lower bound $\psi_{\min} > 0$ (e.g., $\psi_{\min} = 10^{-6}$) is enforced: $\psi_i^{(t+1)} \leftarrow \max(\psi_i^{(t+1)}, \psi_{\min})$, and any active boundary constraints are flagged diagnostically.

### 4.4 Monotonic ascent and convergence {#sec-convergence}

We now prove that each EM iteration is guaranteed not to decrease the observed-data log-likelihood.

**Theorem 3 (Monotonic ascent of the EM Algorithm).** Let $\{\boldsymbol{\theta}^{(t)}\}_{t \ge 0}$ be the sequence of iterates produced by Theorems 1 and 2 in the interior of $\Theta$. Then for every $t \ge 0$,

$$
\ell(\boldsymbol{\theta}^{(t+1)}) \ge \ell(\boldsymbol{\theta}^{(t)}),
$$

with strict inequality whenever $\boldsymbol{\theta}^{(t+1)}$ strictly increases $Q(\cdot \mid \boldsymbol{\theta}^{(t)})$ over $\boldsymbol{\theta}^{(t)}$.

**Proof.** For any $\boldsymbol{\theta} \in \Theta$ and any realization $\mathbf{F}$, Bayes' rule gives

$$
\ln p(\tilde{\mathbf{X}} \mid \boldsymbol{\theta}) = \ln p(\tilde{\mathbf{X}}, \mathbf{F} \mid \boldsymbol{\theta}) - \ln p(\mathbf{F} \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}).
$$

Taking the expectation of both sides with respect to the posterior distribution $p(\mathbf{F} \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t)})$ leaves the left-hand side unchanged (as $\ell(\boldsymbol{\theta}) = \ln p(\tilde{\mathbf{X}} \mid \boldsymbol{\theta})$ does not depend on $\mathbf{F}$) and yields

$$
\ell(\boldsymbol{\theta}) = Q(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(t)}) + H(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(t)}),
$$

where $H(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(t)}) = -\mathbb{E}_{\mathbf{F} \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t)}}[\ln p(\mathbf{F} \mid \tilde{\mathbf{X}}; \boldsymbol{\theta})]$. Subtracting this identity at $\boldsymbol{\theta} = \boldsymbol{\theta}^{(t)}$ from its value at $\boldsymbol{\theta} = \boldsymbol{\theta}^{(t+1)}$ gives

$$
\begin{aligned}
\ell(\boldsymbol{\theta}^{(t+1)}) - \ell(\boldsymbol{\theta}^{(t)}) &= \left[Q(\boldsymbol{\theta}^{(t+1)} \mid \boldsymbol{\theta}^{(t)}) - Q(\boldsymbol{\theta}^{(t)} \mid \boldsymbol{\theta}^{(t)})\right] \\
&\quad + \mathbb{E}_{\mathbf{F} \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t)}}\left[\ln \frac{p(\mathbf{F} \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t)})}{p(\mathbf{F} \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t+1)})}\right].
\end{aligned}
$$

The first bracketed term is nonnegative by definition of the M-step maximization: $Q(\boldsymbol{\theta}^{(t+1)} \mid \boldsymbol{\theta}^{(t)}) \ge Q(\boldsymbol{\theta}^{(t)} \mid \boldsymbol{\theta}^{(t)})$. The second term is the Kullback-Leibler divergence $D_{\mathrm{KL}}(p(\cdot \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t)}) \,\|\, p(\cdot \mid \tilde{\mathbf{X}}; \boldsymbol{\theta}^{(t+1)}))$, which is nonnegative by Jensen's inequality applied to the strictly concave function $\ln(\cdot)$:

$$
-\mathbb{E}_{p^{(t)}}\left[\ln \frac{p^{(t+1)}(\mathbf{F})}{p^{(t)}(\mathbf{F})}\right] \ge -\ln \mathbb{E}_{p^{(t)}}\left[\frac{p^{(t+1)}(\mathbf{F})}{p^{(t)}(\mathbf{F})}\right] = -\ln \int p^{(t+1)}(\mathbf{F})\,\mathrm{d}\mathbf{F} = -\ln(1) = 0.
$$

Therefore $\ell(\boldsymbol{\theta}^{(t+1)}) - \ell(\boldsymbol{\theta}^{(t)}) \ge 0$.

When $\mathbf{S}_n \succ \mathbf{0}$, the observed-data log-likelihood is bounded above by the saturated Gaussian log-likelihood $-\frac{np}{2}\ln(2\pi) - \frac{n}{2}(\ln|\mathbf{S}_n| + p)$. Consequently, the monotone sequence $\{\ell(\boldsymbol{\theta}^{(t)})\}$ converges to a finite limit, and under standard regularity conditions the iterates converge to a stationary point of $\ell(\boldsymbol{\theta})$ satisfying the first-order MLE equations $\mathrm{diag}(\hat{\boldsymbol{\Sigma}}) = \mathrm{diag}(\mathbf{S}_n)$ and $\hat{\boldsymbol{\Sigma}}^{-1}(\mathbf{S}_n - \hat{\boldsymbol{\Sigma}})\hat{\boldsymbol{\Sigma}}^{-1}\hat{\mathbf{L}} = \mathbf{0}$.

## 5. Orthogonal factor rotation {#sec-rotation}

Because $\hat{\mathbf{L}}$ is only unique up to orthogonal transformation $\hat{\mathbf{L}}^{\ast} = \hat{\mathbf{L}}\mathbf{T}$ with $\mathbf{T} \in \mathcal{O}(m)$ (Proposition 2), raw maximum likelihood loadings frequently spread moderate weights across multiple factors, hindering substantive interpretation. Factor rotation selects $\mathbf{T} \in \mathcal{O}(m)$ to approximate Thurstone's **simple structure**, wherein each variable loads heavily on at most one factor and close to zero on the remaining factors.

The most widely used orthogonal criterion is Kaiser's **Varimax** objective. Given row-normalized loadings $\mathbf{A} \in \mathbb{R}^{p \times m}$ with entries $a_{ij} = \hat{\ell}_{ij} / \hat{h}_i$ (Kaiser normalization, ensuring equal weight across variables with differing communalities), define $\mathbf{B} = \mathbf{A}\mathbf{T}$. Varimax maximizes the sum across factors of the sample variances of squared loadings:

$$
V(\mathbf{T}) = \frac{1}{p}\sum_{j=1}^{m}\left[\sum_{i=1}^{p} b_{ij}^4 - \frac{1}{p}\left(\sum_{i=1}^{p} b_{ij}^2\right)^2\right].
$$

Large values of $V(\mathbf{T})$ drive squared entries $b_{ij}^2$ within each column toward $0$ or $1$. Maximization over the Stiefel manifold $\mathcal{O}(m)$ proceeds efficiently via iterative singular value decomposition (SVD): given current $\mathbf{T}^{(r)}$ and $\mathbf{B}^{(r)} = \mathbf{A}\mathbf{T}^{(r)}$, compute the gradient matrix (up to a factor of $4$)

$$
\mathbf{G}^{(r)} = \mathbf{B}^{(r)} \odot \left((\mathbf{B}^{(r)})^{\odot 2} - \frac{1}{p}\mathbf{1}_p\mathbf{1}_p^\top (\mathbf{B}^{(r)})^{\odot 2}\right),
$$

form the SVD $\mathbf{A}^\top \mathbf{G}^{(r)} = \mathbf{U}\mathbf{D}\mathbf{W}^\top$, and update $\mathbf{T}^{(r+1)} = \mathbf{U}\mathbf{W}^\top$. After convergence, rescaling rows back by $\hat{h}_i$ yields the rotated loadings $\hat{\mathbf{L}}^{\ast} = \hat{\mathbf{L}}\mathbf{T}^{\ast}$.

## 6. Factor scoring {#sec-scoring}

Once $(\hat{\boldsymbol{\mu}}, \hat{\mathbf{L}}, \hat{\boldsymbol{\Psi}})$ have been estimated (and optionally rotated to $\hat{\mathbf{L}}^{\ast}$), applied analyses often require individual latent factor estimates $\hat{\mathbf{f}}_k \in \mathbb{R}^m$ for each observation $\tilde{\mathbf{x}}_k = \mathbf{x}_k - \hat{\boldsymbol{\mu}}$. Two classical linear estimators dominate practice.

### 6.1 Thomson's regression estimator {#sec-thomson}

Treating $\mathbf{f}_k \sim \mathcal{N}_m(\mathbf{0}_m, \mathbf{I}_m)$ as random, the estimator minimizing expected squared prediction error $\mathbb{E}[\|\hat{\mathbf{f}}_k - \mathbf{f}_k\|_2^2]$ is the conditional expectation $\mathbb{E}[\mathbf{f}_k \mid \tilde{\mathbf{x}}_k]$. By Theorem 1, plugging in the MLE parameters gives **Thomson's regression score**:

$$
\hat{\mathbf{f}}_k^{\mathrm{reg}} = \hat{\mathbf{L}}^\top \hat{\boldsymbol{\Sigma}}^{-1} \tilde{\mathbf{x}}_k = \left(\mathbf{I}_m + \hat{\mathbf{L}}^\top \hat{\boldsymbol{\Psi}}^{-1}\hat{\mathbf{L}}\right)^{-1}\hat{\mathbf{L}}^\top \hat{\boldsymbol{\Psi}}^{-1}\tilde{\mathbf{x}}_k.
$$

Thomson's estimator coincides identically with the E-step posterior mean $\mathbf{m}_k$ at convergence. Because of the prior precision term $\mathbf{I}_m$, it exhibits Bayesian shrinkage toward zero: $\mathbb{E}[\hat{\mathbf{f}}_k^{\mathrm{reg}} \mid \mathbf{f}_k] = (\mathbf{I}_m + \hat{\mathbf{L}}^\top \hat{\boldsymbol{\Psi}}^{-1}\hat{\mathbf{L}})^{-1}(\hat{\mathbf{L}}^\top \hat{\boldsymbol{\Psi}}^{-1}\hat{\mathbf{L}})\mathbf{f}_k \neq \mathbf{f}_k$, trading a small conditional bias for minimum mean squared error.

### 6.2 Bartlett's weighted least squares estimator {#sec-bartlett}

Treating $\mathbf{f}_k$ instead as a fixed unknown parameter vector in the heteroscedastic linear model $\tilde{\mathbf{x}}_k = \hat{\mathbf{L}}\mathbf{f}_k + \boldsymbol{\varepsilon}_k$ with $\mathrm{Cov}(\boldsymbol{\varepsilon}_k) = \hat{\boldsymbol{\Psi}}$, minimizing the weighted least squares criterion $(\tilde{\mathbf{x}}_k - \hat{\mathbf{L}}\mathbf{f}_k)^\top \hat{\boldsymbol{\Psi}}^{-1}(\tilde{\mathbf{x}}_k - \hat{\mathbf{L}}\mathbf{f}_k)$ with respect to $\mathbf{f}_k$ yields **Bartlett's factor score**:

$$
\hat{\mathbf{f}}_k^{\mathrm{WLS}} = \left(\hat{\mathbf{L}}^\top \hat{\boldsymbol{\Psi}}^{-1}\hat{\mathbf{L}}\right)^{-1}\hat{\mathbf{L}}^\top \hat{\boldsymbol{\Psi}}^{-1}\tilde{\mathbf{x}}_k,
$$

assuming $\hat{\mathbf{L}}$ has full column rank $m$. Conditioning on $\mathbf{f}_k$,

$$
\mathbb{E}\left[\hat{\mathbf{f}}_k^{\mathrm{WLS}} \,\middle|\, \mathbf{f}_k\right] = \left(\hat{\mathbf{L}}^\top \hat{\boldsymbol{\Psi}}^{-1}\hat{\mathbf{L}}\right)^{-1}\hat{\mathbf{L}}^\top \hat{\boldsymbol{\Psi}}^{-1}\hat{\mathbf{L}}\mathbf{f}_k = \mathbf{f}_k,
$$

so Bartlett's estimator is conditionally unbiased (and by the Gauss-Markov theorem achieves minimum variance among all conditionally unbiased linear estimators), at the cost of slightly higher unconditional mean squared error than Thomson's estimator.

## 7. Model selection and Comparison with PCA {#sec-model-selection-pca}

### 7.1 Identifiability and the likelihood ratio test {#sec-lrt}

An unrestricted $p \times p$ symmetric covariance matrix has $\frac{1}{2}p(p + 1)$ free parameters. The $m$-factor model specifies $pm$ entries in $\mathbf{L}$ and $p$ entries in $\boldsymbol{\Psi}$, minus $\frac{1}{2}m(m - 1)$ rotational redundancies from Proposition 2. The net **degrees of freedom** $\nu$ available to test the structural hypothesis $H_0: \boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top + \boldsymbol{\Psi}$ against an unrestricted positive definite $\boldsymbol{\Sigma}$ are therefore

$$
\nu = \frac{p(p + 1)}{2} - \left(pm + p - \frac{m(m - 1)}{2}\right) = \frac{1}{2}\left[(p - m)^2 - p - m\right].
$$

Identifiability requires $\nu \ge 0$, and goodness-of-fit testing requires $\nu > 0$. Comparing the saturated log-likelihood $\ell(\mathbf{S}_n)$ to the fitted factor log-likelihood $\ell(\hat{\mathbf{L}}, \hat{\boldsymbol{\Psi}})$ produces the likelihood ratio discrepancy

$$
D_n = \frac{2}{n}\left(\ell(\mathbf{S}_n) - \ell(\hat{\mathbf{L}}, \hat{\boldsymbol{\Psi}})\right) = \ln|\hat{\boldsymbol{\Sigma}}| - \ln|\mathbf{S}_n| + \mathrm{tr}\left(\hat{\boldsymbol{\Sigma}}^{-1}\mathbf{S}_n\right) - p \ge 0.
$$

At an exact interior MLE, $\mathrm{tr}(\hat{\boldsymbol{\Sigma}}^{-1}\mathbf{S}_n) = p$, reducing $D_n$ to $\ln|\hat{\boldsymbol{\Sigma}}| - \ln|\mathbf{S}_n|$. To improve finite-sample chi-square accuracy, Bartlett introduced the adjusted test statistic

$$
T = \left(n - 1 - \frac{2p + 4m + 5}{6}\right) D_n \xrightarrow{d} \chi^2_\nu \qquad \text{under } H_0 \text{ as } n \to \infty.
$$

In sequential model selection, one tests $m = 1, 2, \dots$ until the smallest $m$ is reached for which $H_0$ is not rejected at a chosen significance level $\alpha$ (typically $\alpha = 0.05$).

### 7.2 Structural comparison between Factor Analysis and PCA {#sec-fa-vs-pca}

Although Principal Component Analysis (PCA) and Factor Analysis both reduce dimensionality via linear subspaces, their statistical formulations and objectives differ fundamentally.

| Aspect                  | Factor Analysis (MLE / EM)                                                                                         | Principal Component Analysis (PCA)                                                                                    |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| Statistical formulation | Generative latent-variable model $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{f} + \boldsymbol{\varepsilon}$ | Deterministic variance-maximizing orthogonal projection $\mathbf{z} = \mathbf{W}^\top(\mathbf{x} - \boldsymbol{\mu})$ |
| Variance modeled        | Separates shared variance (communality $h_i^2$) from unique error ($\psi_i$)                                       | Captures total variance of all observed variables indiscriminately                                                    |
| Noise assumption        | Diagonal heteroscedastic specific variance $\boldsymbol{\Psi} = \mathrm{diag}(\psi_1, \dots, \psi_p)$        | No explicit noise model (isotropic $\boldsymbol{\Psi} = \sigma^2\mathbf{I}_p$ in Probabilistic PCA)                   |
| Scale invariance        | Scale-equivariant under arbitrary diagonal rescaling $\mathbf{D}\mathbf{x}$                                        | Sensitive to variable scaling unless standardized beforehand                                                          |
| Nesting of components   | Changing $m$ alters all estimated factor loadings                                                                  | Top $m$ principal components are nested subsets of the top $m+1$ components                                           |
| Rotational freedom      | Orthogonal rotations $\mathbf{L}\mathbf{T}$ preserve model fit identically                                         | Rotating principal axes destroys sequential variance-maximization ordering                                            |
| Hypothesis testing      | Formal chi-square likelihood ratio test for $m$ ($\nu > 0$)                                                        | Heuristic selection (scree plot, cumulative variance threshold)                                                       |

## 8. Empirical validation {#sec-empirical}

To verify the theoretical properties derived in Sections 2--7, we evaluate our Python implementation (`src/factor_analysis/`) on a reproducible synthetic dataset (`data/synthetic_academic_scores.csv`) consisting of $n = 600$ independent observations across $p = 9$ academic assessment variables driven by $m = 3$ orthogonal latent factors (Quantitative, Verbal, and Spatial reasoning) with heterogeneous variable scales ($\sigma_i \in [8.5, 13.0]$).

Sampling adequacy diagnostics confirm strong factorability: the Kaiser-Meyer-Olkin statistic is $\mathrm{KMO} = 0.7816$, and Bartlett's test of sphericity rejects $\mathbf{R} = \mathbf{I}_9$ decisively ($\chi^2 = 3126.60$, $\mathrm{df} = 36$, $p < 10^{-300}$).

![Monotonic log-likelihood trajectory and convergence rate of EM under Principal Component and random initializations](assets/em-convergence.png)

As predicted by Theorem 3, the EM algorithm exhibits strictly monotonic ascent of the observed-data log-likelihood under both Principal Component initialization (converging in $42$ iterations to $\ell^{\ast} = -18700.4348$ at relative tolerance $10^{-10}$) and random initialization (converging in $53$ iterations to the exact same optimum $\ell^{\ast} = -18700.4348$).

To illustrate empirically why Principal Component extraction is unsuitable as a final estimator ([Section 3.1](#sec-pc-method)), the table below contrasts converged EM MLE against unstandardized Principal Component extraction at the true factor dimension $m = 3$.

| Validation metric ($m = 3$) | EM MLE | Principal Component FA |
| ---------------------------- | ------------------------------------ | ------------------------------------ |
| Observed log-likelihood $\ell$ | $-18700.43$ | $-18878.02$ |
| Sample covariance residual $\lVert\mathbf{S}_n - \hat{\boldsymbol{\Sigma}}\rVert_F$ | $6.37$ | $43.34$ |
| Correlation residual $\lVert\mathbf{R}_n - \hat{\mathbf{R}}\rVert_F$ | $0.0526$ | $0.3821$ ($7.3\times$ larger) |
| Standardized uniqueness MAE (mean bias) | $0.0239$ ($+0.0009$) | $0.0866$ ($-0.0866$) |
| Bartlett LRT discrepancy $T$ ($\nu = 12$) | $11.88$ ($p = 0.456$) | $363.01$ ($p = 2.52 \times 10^{-70}$) |
| Correlation residual under $20\times$ rescaling of 2 variables | $0.0526$ (exact invariance) | $0.5803$ ($11.0\times$ larger) |

![Diagnostic comparison of EM MLE and Principal Component factor extraction: correlation residuals, specific variance underestimation, and scale-invariance stress test](assets/em-vs-pc-validation.png)

Three structural failure modes of Principal Component extraction are immediately visible. First, because PC extraction minimizes total rank-$m$ error while ignoring $\boldsymbol{\Psi}$, it inflates communalities to fit diagonal variance, leaving systematic off-diagonal correlation residuals ($7.3\times$ larger in Frobenius norm than EM) and failing the goodness-of-fit test catastrophically ($T = 363.01$, $p = 2.52 \times 10^{-70}$). Second, it systematically underestimates every variable's specific variance $\psi_i$ (mean standardized bias $-0.0866$, compared to $+0.0009$ for EM). Third, rescaling two variables (`probability` and `vocabulary`) by a factor $s \in \{1, 2, 5, 10, 20\}$ leaves EM's correlation residual strictly unchanged at $0.0526$ (confirming Proposition 3), whereas PC's residual degrades monotonically from $0.3821$ to $0.5803$.

![Comparison of standardized ground-truth loadings, unrotated EM estimates, and Varimax-rotated EM estimates](assets/loadings-comparison.png)

Illustrating Proposition 2 and [Section 5](#sec-rotation), unrotated EM loadings reproduce $\hat{\boldsymbol{\Sigma}}$ accurately but mix the three cognitive domains across all factors. Applying Kaiser-normalized Varimax rotation recovers the sparse ground-truth structure with Tucker congruence coefficients $\phi = (0.9988, 0.9983, 0.9983)$ (mean $\bar{\phi} = 0.9985$). Thomson and Bartlett factor scores agree closely across all three recovered factors (pairwise correlations $0.9990$, $0.9995$, and $0.9992$), while unit tests confirm exact conditional unbiasedness of Bartlett's estimator and lower unconditional MSE for Thomson's estimator.

| Candidate $m$ | Degrees of freedom $\nu$ | Log-likelihood $\ell^{\ast}$ | Bartlett LRT $T$ | $p$-value               | Decision ($\alpha = 0.05$) |
| ------------- | ------------------------ | ----------------------- | ---------------- | ----------------------- | -------------------------- |
| $1$           | $27$                     | $-19646.03$             | $1885.75$        | $< 10^{-300}$           | Reject                     |
| $2$           | $19$                     | $-19171.79$             | $944.91$         | $3.01 \times 10^{-188}$ | Reject                     |
| $3$           | $12$                     | $-18700.43$             | $11.88$          | $0.456$                 | Adequate fit               |
| $4$           | $6$                      | $-18696.72$             | $4.52$           | $0.607$                 | Over-specified             |

![Scree plot of sample correlation eigenvalues and Bartlett-corrected Likelihood Ratio Test across candidate factor dimensions](assets/model-selection-diagnostics.png)

Both the Scree spectrum (three correlation eigenvalues exceeding the Kaiser threshold $\lambda = 1$) and the Bartlett-corrected Likelihood Ratio Test (first non-rejected dimension at $m = 3$ with $T = 11.88$ on $\nu = 12$ degrees of freedom, $p = 0.456$) unambiguously identify the true latent dimensionality $m = 3$.
