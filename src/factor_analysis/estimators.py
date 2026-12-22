"""Estimators for the Orthogonal Factor Model: EM (MLE) and Principal Components."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import linalg

from factor_analysis.rotation import RotationResult, varimax_rotation
from factor_analysis.scoring import bartlett_wls_scores, thomson_regression_scores


def _as_2d_float(X: object) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D data matrix, got shape {arr.shape}.")
    if arr.shape[0] < 2:
        raise ValueError(f"Expected at least 2 observations, got {arr.shape[0]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input data matrix contains NaN or infinite values.")
    return arr


def gaussian_log_likelihood(
    sample_cov: np.ndarray,
    loadings: np.ndarray,
    specific_variances: np.ndarray,
    n_samples: int,
) -> float:
    """Evaluate the exact observed-data Gaussian log-likelihood using Woodbury identities.

    For Sigma = L L^T + Psi and centered sample covariance S_n = (1/n) sum x_k x_k^T:
        l(L, Psi) = -(n*p/2) ln(2*pi) - (n/2) [ ln|Sigma| + tr(Sigma^{-1} S_n) ].

    Exploiting M = I_m + L^T Psi^{-1} L:
        ln|Sigma| = sum_i ln(psi_i) + ln|M|
        tr(Sigma^{-1} S_n) = sum_i (s_ii / psi_i) - tr(M^{-1} L^T Psi^{-1} S_n Psi^{-1} L).
    """
    S = np.asarray(sample_cov, dtype=float)
    L = np.asarray(loadings, dtype=float)
    psi = np.asarray(specific_variances, dtype=float)
    p, m = L.shape

    if np.any(psi <= 0.0):
        raise ValueError("All specific variances must be strictly positive.")

    inv_psi_L = L / psi[:, None]  # (p, m)
    M = np.eye(m, dtype=float) + L.T @ inv_psi_L  # (m, m), SPD
    chol_M, lower = linalg.cho_factor(M, lower=True)

    logdet_M = 2.0 * float(np.sum(np.log(np.diag(chol_M))))
    logdet_sigma = float(np.sum(np.log(psi))) + logdet_M

    # tr(Sigma^{-1} S) = tr(Psi^{-1} S) - tr(M^{-1} (Psi^{-1} L)^T S (Psi^{-1} L))
    quad = inv_psi_L.T @ S @ inv_psi_L
    M_inv_quad = linalg.cho_solve((chol_M, lower), quad)
    trace_term = float(np.sum(np.diag(S) / psi) - np.trace(M_inv_quad))

    return float(-0.5 * n_samples * (p * np.log(2.0 * np.pi) + logdet_sigma + trace_term))


class PrincipalComponentFA:
    """Principal Component factor extraction for the Orthogonal Factor Model.

    Retains the top m eigenpairs of the sample covariance (or correlation) matrix:
        L_hat = [sqrt(lambda_1) e_1, ..., sqrt(lambda_m) e_m],
        psi_hat_i = s_ii - sum_{j=1}^m l_hat_{ij}^2.
    """

    def __init__(
        self,
        n_factors: int,
        use_correlation: bool = False,
        min_psi: float = 1e-6,
    ) -> None:
        if n_factors < 1:
            raise ValueError(f"n_factors must be >= 1, got {n_factors}.")
        if min_psi <= 0.0:
            raise ValueError(f"min_psi must be strictly positive, got {min_psi}.")
        self.n_factors = n_factors
        self.use_correlation = use_correlation
        self.min_psi = min_psi

        self.mean_: np.ndarray
        self.scale_: np.ndarray
        self.sample_cov_: np.ndarray
        self.eigenvalues_: np.ndarray
        self.loadings_: np.ndarray
        self.specific_variances_: np.ndarray
        self.communalities_: np.ndarray
        self.log_likelihood_: float
        self.n_samples_: int
        self.n_features_: int

    def fit(self, X: np.ndarray) -> PrincipalComponentFA:
        """Fit the Principal Component factor model to data matrix X of shape (n, p)."""
        data = _as_2d_float(X)
        n, p = data.shape
        if self.n_factors >= p:
            raise ValueError(
                f"n_factors={self.n_factors} must be strictly less than n_features={p}."
            )

        self.n_samples_ = n
        self.n_features_ = p
        self.mean_ = np.mean(data, axis=0)
        centered = data - self.mean_

        if self.use_correlation:
            self.scale_ = np.std(centered, axis=0, ddof=0)
            if np.any(self.scale_ == 0.0):
                raise ValueError("Cannot standardize a zero-variance feature.")
            working = centered / self.scale_
        else:
            self.scale_ = np.ones(p, dtype=float)
            working = centered

        S = (working.T @ working) / n
        S = 0.5 * (S + S.T)
        self.sample_cov_ = S

        eigvals, eigvecs = linalg.eigh(S)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        self.eigenvalues_ = eigvals

        top_vals = eigvals[: self.n_factors]
        top_vecs = eigvecs[:, : self.n_factors]
        # Deterministic column sign convention
        for j in range(self.n_factors):
            idx = int(np.argmax(np.abs(top_vecs[:, j])))
            if top_vecs[idx, j] < 0.0:
                top_vecs[:, j] *= -1.0

        L = top_vecs * np.sqrt(top_vals)[None, :]
        communalities = np.sum(L**2, axis=1)
        psi = np.maximum(np.diag(S) - communalities, self.min_psi)

        self.loadings_ = L
        self.communalities_ = communalities
        self.specific_variances_ = psi
        self.log_likelihood_ = gaussian_log_likelihood(S, L, psi, n)
        return self

    def reconstructed_covariance(self) -> np.ndarray:
        """Return Sigma_hat = L_hat L_hat^T + Psi_hat."""
        return self.loadings_ @ self.loadings_.T + np.diag(self.specific_variances_)

    def residual_covariance(self) -> np.ndarray:
        """Return residual matrix S_n - Sigma_hat."""
        return self.sample_cov_ - self.reconstructed_covariance()

    def rotate(
        self,
        method: Literal["varimax"] = "varimax",
        normalize: bool = True,
    ) -> RotationResult:
        """Apply orthogonal rotation to the estimated loading matrix."""
        if method != "varimax":
            raise ValueError(f"Unsupported rotation method: {method!r}.")
        return varimax_rotation(self.loadings_, normalize=normalize)

    def transform(
        self,
        X: np.ndarray,
        method: Literal["regression", "bartlett"] = "regression",
        loadings: np.ndarray | None = None,
    ) -> np.ndarray:
        """Estimate latent factor scores for observations X."""
        data = _as_2d_float(X)
        working = (data - self.mean_) / self.scale_
        L = self.loadings_ if loadings is None else np.asarray(loadings, dtype=float)
        if method == "regression":
            return thomson_regression_scores(working, L, self.specific_variances_)
        if method == "bartlett":
            return bartlett_wls_scores(working, L, self.specific_variances_)
        raise ValueError(f"Unsupported scoring method: {method!r}.")


class FactorAnalysisEM:
    """Maximum Likelihood Factor Analysis estimated via the EM algorithm.

    Alternates between exact Woodbury-stabilized E-steps and closed-form M-steps
    using the sufficient statistic S_n = (1/n) sum_k (x_k - x_bar)(x_k - x_bar)^T:

    E-step:
        V^{(t)} = (I_m + (L^{(t)})^T (Psi^{(t)})^{-1} L^{(t)})^{-1}
        beta^{(t)} = V^{(t)} (L^{(t)})^T (Psi^{(t)})^{-1}
        C_xf = S_n (beta^{(t)})^T
        C_ff = V^{(t)} + beta^{(t)} S_n (beta^{(t)})^T

    M-step:
        L^{(t+1)} = C_xf C_ff^{-1}
        Psi^{(t+1)} = diag(S_n - L^{(t+1)} C_xf^T)
    """

    def __init__(
        self,
        n_factors: int,
        max_iter: int = 1000,
        tol: float = 1e-8,
        min_psi: float = 1e-6,
        init: Literal["pc", "random"] = "pc",
        random_state: int | None = 42,
    ) -> None:
        if n_factors < 1:
            raise ValueError(f"n_factors must be >= 1, got {n_factors}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
        if tol <= 0.0:
            raise ValueError(f"tol must be strictly positive, got {tol}.")
        if min_psi <= 0.0:
            raise ValueError(f"min_psi must be strictly positive, got {min_psi}.")
        if init not in ("pc", "random"):
            raise ValueError(f"init must be 'pc' or 'random', got {init!r}.")

        self.n_factors = n_factors
        self.max_iter = max_iter
        self.tol = tol
        self.min_psi = min_psi
        self.init = init
        self.random_state = random_state

        self.mean_: np.ndarray
        self.sample_cov_: np.ndarray
        self.loadings_: np.ndarray
        self.specific_variances_: np.ndarray
        self.communalities_: np.ndarray
        self.beta_: np.ndarray
        self.posterior_cov_: np.ndarray
        self.log_likelihood_: float
        self.log_likelihood_history_: list[float]
        self.n_iter_: int
        self.converged_: bool
        self.heywood_indices_: np.ndarray
        self.n_samples_: int
        self.n_features_: int

    def _initialize_parameters(self, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = S.shape[0]
        m = self.n_factors
        diag_S = np.diag(S)

        if self.init == "pc":
            eigvals, eigvecs = linalg.eigh(S)
            order = np.argsort(eigvals)[::-1]
            top_vals = np.maximum(eigvals[order[:m]], 1e-8)
            top_vecs = eigvecs[:, order[:m]]
            # Slightly damp initial PC loadings so initial psi stays well inside interior
            L0 = top_vecs * np.sqrt(0.85 * top_vals)[None, :]
            psi0 = np.maximum(
                diag_S - np.sum(L0**2, axis=1), np.maximum(0.1 * diag_S, self.min_psi)
            )
            return L0, psi0

        rng = np.random.default_rng(self.random_state)
        scales = np.sqrt(np.maximum(diag_S, self.min_psi))
        L0 = rng.normal(loc=0.0, scale=0.3, size=(p, m)) * scales[:, None]
        psi0 = np.maximum(diag_S - np.sum(L0**2, axis=1), np.maximum(0.2 * diag_S, self.min_psi))
        return L0, psi0

    @staticmethod
    def _e_step_moments(
        S: np.ndarray, L: np.ndarray, psi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute posterior covariance V, projection beta, and sufficient moments (C_xf, C_ff)."""
        m = L.shape[1]
        inv_psi_L = L / psi[:, None]  # (p, m)
        M = np.eye(m, dtype=float) + L.T @ inv_psi_L  # (m, m) SPD
        chol_M, lower = linalg.cho_factor(M, lower=True)

        V = linalg.cho_solve((chol_M, lower), np.eye(m, dtype=float))
        V = 0.5 * (V + V.T)
        beta = linalg.cho_solve((chol_M, lower), inv_psi_L.T)  # (m, p)

        C_xf = S @ beta.T  # (p, m)
        C_ff = V + beta @ C_xf  # (m, m)
        C_ff = 0.5 * (C_ff + C_ff.T)
        return V, beta, C_xf, C_ff

    def fit(self, X: np.ndarray) -> FactorAnalysisEM:
        """Fit the Gaussian Orthogonal Factor Model via Expectation-Maximization."""
        data = _as_2d_float(X)
        n, p = data.shape
        if self.n_factors >= p:
            raise ValueError(
                f"n_factors={self.n_factors} must be strictly less than n_features={p}."
            )

        self.n_samples_ = n
        self.n_features_ = p
        self.mean_ = np.mean(data, axis=0)
        centered = data - self.mean_
        S = (centered.T @ centered) / n
        S = 0.5 * (S + S.T)
        self.sample_cov_ = S
        diag_S = np.diag(S)

        L, psi = self._initialize_parameters(S)
        ll_prev = gaussian_log_likelihood(S, L, psi, n)
        history = [ll_prev]
        converged = False
        n_iter = 0

        for iteration in range(1, self.max_iter + 1):
            n_iter = iteration
            # E-step
            _, _, C_xf, C_ff = self._e_step_moments(S, L, psi)

            # M-step for L: solve C_ff L_new^T = C_xf^T
            L_new = linalg.solve(C_ff, C_xf.T, assume_a="pos").T

            # M-step for Psi: diag(S - L_new C_xf^T)
            psi_raw = diag_S - np.sum(L_new * C_xf, axis=1)
            psi_new = np.maximum(psi_raw, self.min_psi)

            ll_new = gaussian_log_likelihood(S, L_new, psi_new, n)
            history.append(ll_new)

            L, psi = L_new, psi_new
            if abs(ll_new - ll_prev) <= self.tol * (1.0 + abs(ll_prev)):
                converged = True
                break
            ll_prev = ll_new

        # Canonicalize via SVD of L for stable unrotated representation (preserves L L^T)
        u, s, _ = linalg.svd(L, full_matrices=False)
        for j in range(self.n_factors):
            idx = int(np.argmax(np.abs(u[:, j])))
            if u[idx, j] < 0.0:
                u[:, j] *= -1.0
        L = u * s[None, :]

        V, beta, _, _ = self._e_step_moments(S, L, psi)

        self.loadings_ = L
        self.specific_variances_ = psi
        self.communalities_ = np.sum(L**2, axis=1)
        self.beta_ = beta
        self.posterior_cov_ = V
        self.log_likelihood_ = history[-1]
        self.log_likelihood_history_ = history
        self.n_iter_ = n_iter
        self.converged_ = converged
        self.heywood_indices_ = np.where(psi <= self.min_psi * (1.0 + 1e-6))[0]
        return self

    def reconstructed_covariance(self) -> np.ndarray:
        """Return fitted covariance matrix Sigma_hat = L_hat L_hat^T + Psi_hat."""
        return self.loadings_ @ self.loadings_.T + np.diag(self.specific_variances_)

    def residual_covariance(self) -> np.ndarray:
        """Return residual covariance S_n - Sigma_hat."""
        return self.sample_cov_ - self.reconstructed_covariance()

    def log_likelihood(self, X: np.ndarray) -> float:
        """Evaluate total Gaussian log-likelihood on a dataset X."""
        data = _as_2d_float(X)
        if data.shape[1] != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {data.shape[1]}.")
        centered = data - self.mean_
        S = (centered.T @ centered) / data.shape[0]
        return gaussian_log_likelihood(S, self.loadings_, self.specific_variances_, data.shape[0])

    def score(self, X: np.ndarray) -> float:
        """Return average per-sample log-likelihood on X."""
        data = _as_2d_float(X)
        return self.log_likelihood(data) / data.shape[0]

    def rotate(
        self,
        method: Literal["varimax"] = "varimax",
        normalize: bool = True,
    ) -> RotationResult:
        """Apply orthogonal rotation to the MLE loading matrix."""
        if method != "varimax":
            raise ValueError(f"Unsupported rotation method: {method!r}.")
        return varimax_rotation(self.loadings_, normalize=normalize)

    def transform(
        self,
        X: np.ndarray,
        method: Literal["regression", "bartlett"] = "regression",
        loadings: np.ndarray | None = None,
    ) -> np.ndarray:
        """Estimate latent factor scores for observations X."""
        data = _as_2d_float(X)
        centered = data - self.mean_
        L = self.loadings_ if loadings is None else np.asarray(loadings, dtype=float)
        if method == "regression":
            return thomson_regression_scores(centered, L, self.specific_variances_)
        if method == "bartlett":
            return bartlett_wls_scores(centered, L, self.specific_variances_)
        raise ValueError(f"Unsupported scoring method: {method!r}.")
