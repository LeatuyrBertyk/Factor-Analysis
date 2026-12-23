# Expectation-Maximization in Factor Analysis

> A self-contained mathematical report and Python implementation of the classical **Orthogonal Factor Model**, featuring Maximum Likelihood Estimation (MLE) via the Expectation-Maximization (EM) algorithm, Principal Component factor extraction, Kaiser-normalized Varimax rotation, Thomson and Bartlett factor scoring, and statistical diagnostics.

The full theoretical treatment, including explicit derivations of the E-step posterior moments, M-step closed-form matrix calculus updates, and monotonic ascent proof, is provided in the [Technical Report (PDF)](docs/factor-analysis-em-report.pdf) and [Markdown source](docs/factor-analysis-em-report.md).

## Reading guide

The diagram below summarizes the core estimation flow (left) and separates optional downstream topics (right), mapped directly to sections in [factor-analysis-em-report.pdf](docs/factor-analysis-em-report.pdf):

![Reading pipeline for EM Factor Analysis](docs/assets/factor-analysis-pipeline.svg)

## Key capabilities

- `FactorAnalysisEM`: Maximum Likelihood EM estimator with E-steps and M-steps accelerated by the Woodbury matrix identity and Matrix Determinant Lemma ($O(p^2 m + m^3)$ per iteration), exact log-likelihood tracking, Heywood case boundary protection, and both Principal Component and random initializations.
- `PrincipalComponentFA`: Closed-form spectral baseline supporting both covariance and correlation matrices.
- `varimax_rotation`: SVD-based iterative orthomax/Varimax optimizer with optional Kaiser row normalization and canonical column ordering.
- `thomson_regression_scores` and `bartlett_wls_scores`: Minimum-MSE posterior mean scoring (Thomson) and conditionally unbiased weighted least squares scoring (Bartlett).
- `diagnostics`: Bartlett-corrected chi-square Likelihood Ratio Test for selecting the latent dimension $m$, Kaiser-Meyer-Olkin (KMO) sampling adequacy, Bartlett's test of sphericity, and Tucker's congruence coefficient with optimal column alignment.
- `data`: Deterministic generator for heterogeneous-scale Gaussian factor datasets with CSV export and ground-truth metadata.

## Getting started

Clone the repository:

```bash
git clone https://github.com/LeatuyrBertyk/Factor-Analysis.git
cd Factor-Analysis
```

All packaging metadata and dependencies are managed solely in [`pyproject.toml`](pyproject.toml). Core modules require **Python 3.10+** (`numpy`, `scipy`, `pandas`, and `matplotlib`).

Set up a local environment with **one** of the following:

<details open>
<summary><b>pip / venv (Recommended)</b></summary>

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e ".[dev]"           # Use `pip install -e .` for runtime only
```

</details>

<details>
<summary><b>uv</b></summary>

```bash
uv venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

</details>

<details>
<summary><b>Conda</b></summary>

```bash
conda create -n factor-analysis python=3.11 -y
conda activate factor-analysis
pip install -e ".[dev]"
```

</details>

## Quick usage

```python
from factor_analysis import (
    FactorAnalysisEM,
    kaiser_meyer_olkin,
    likelihood_ratio_test,
    load_dataset_csv,
)

# 1. Load observed variables from CSV
df = load_dataset_csv("data/synthetic_academic_scores.csv")
X = df.to_numpy(dtype=float)

# 2. Check sampling adequacy
kmo = kaiser_meyer_olkin(X)
print(f"KMO overall: {kmo.overall:.4f}")

# 3. Fit a 3-factor Maximum Likelihood model via EM
model = FactorAnalysisEM(n_factors=3, max_iter=1000, tol=1e-10, init="pc").fit(X)
print(f"Converged: {model.converged_} in {model.n_iter_} iterations (ll={model.log_likelihood_:.2f})")

# 4. Goodness-of-fit test (Bartlett-corrected LRT)
lrt = likelihood_ratio_test(
    model.sample_cov_, model.loadings_, model.specific_variances_, len(X)
)
print(f"LRT: chi2={lrt.statistic:.2f}, df={lrt.degrees_of_freedom}, p={lrt.p_value:.4f}")

# 5. Apply Kaiser-normalized Varimax rotation and compute Thomson factor scores
rotated = model.rotate(method="varimax", normalize=True)
scores = model.transform(X, method="regression", loadings=rotated.loadings)
```

## Reproducing data and experiments

With your environment activated, regenerate the synthetic CSV dataset (`n = 600` observations across `9` academic indicators driven by `3` latent factors: Quantitative, Verbal, and Spatial reasoning) and run the full empirical analysis pipeline:

```bash
python scripts/generate_dataset.py
python scripts/run_analysis.py
```

If running without editable installation, prefix the commands with `PYTHONPATH=src`.

### Benchmark summary $n = 600, p = 9, m_{\text{true}} = 3$

| Metric                                                                                      | EM MLE (Principal Component init) | EM MLE (Random init) | Principal Component FA |
| ------------------------------------------------------------------------------------------- | --------------------------------- | -------------------- | ---------------------- |
| Iterations to converge ($\text{tol} = 10^{-10}$)                                            | $42$                              | $53$                 | Closed-form            |
| Observed log-likelihood $\ell^*$                                                            | $-18700.43$                       | $-18700.43$          | $-18878.02$            |
| Sample covariance residual $\lVert\mathbf{S}_n - \hat{\mathbf{\Sigma}}\rVert_F$         | $6.37$                            | $6.37$               | $43.34$                |
| Correlation residual $\lVert\mathbf{R}_n - \hat{\mathbf{R}}\rVert_F$                        | $0.0526$                          | $0.0526$             | $0.3821$ ($7.3\times$) |
| Standardized uniqueness MAE (mean bias)                                                     | $0.0239$ ($+0.0009$)              | $0.0239$ ($+0.0009$) | $0.0866$ ($-0.0866$)   |
| Bartlett LRT fit at $m = 3$ ($\nu = 12$)                                                    | $T = 11.88$ ($p = 0.456$)         | $T = 11.88$ ($p = 0.456$) | $T = 363.01$ ($p = 2.5\times 10^{-70}$) |
| Correlation residual under $20\times$ rescaling (2 variables)                               | $0.0526$ (invariant)              | $0.0526$ (invariant) | $0.5803$ ($11.0\times$) |
| Varimax Tucker congruence $\bar{\phi}$                                                      | $0.9985$                          | $0.9985$             | $0.9985$               |

![Comparison of standardized ground-truth loadings, unrotated EM estimates, and Varimax-rotated EM estimates](docs/assets/loadings-comparison.png)

### Why Principal Component extraction underperforms EM MLE

Principal Component extraction leaves $7.3\times$ larger off-diagonal correlation residuals, systematically underestimates every variable's specific variance $\psi_i$ (mean standardized bias $-0.0866$), fails the Bartlett goodness-of-fit test even at the true $m = 3$, and degrades sharply when variable units are rescaled—whereas EM MLE remains strictly scale-equivariant:

![Diagnostic comparison of EM MLE and Principal Component factor extraction](docs/assets/em-vs-pc-validation.png)

## Testing and quality assurance

Run the full suite of 19 unit and mathematical property tests (verifying Woodbury equivalence, monotonic log-likelihood ascent, first-order MLE stationarity, scale equivariance, parity with `scikit-learn`, Varimax orthogonality, Bartlett conditional unbiasedness, and LRT calibration):

```bash
python -m unittest discover -s tests -v
```

If installed with `.[dev]`:

```bash
pytest -v
ruff check src scripts tests
```

## Authorship and AI disclosure

This repository was created as a learning project focused on understanding the overall pipeline and the foundational mathematics of Factor Analysis from first principles.

- Author contribution: studying the conceptual workflow, mathematical foundations, and core ideas of the Orthogonal Factor Model and the EM framework, as well as directing the report structure and experiments.
- AI assistance (Gemini Neon): used to formalize and polish the mathematical report, and to generate the Python implementation, unit test suite, synthetic dataset scripts, empirical comparison plots, and the SVG reading pipeline diagram.

## License

Released under the [MIT License](LICENSE).
