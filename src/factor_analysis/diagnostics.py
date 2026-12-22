"""Diagnostic statistics and hypothesis tests for Factor Analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize, stats


@dataclass(frozen=True)
class LikelihoodRatioTestResult:
    """Result of the chi-square goodness-of-fit test for an m-factor model."""

    n_factors: int
    degrees_of_freedom: int
    statistic: float
    p_value: float
    bartlett_corrected: bool


@dataclass(frozen=True)
class BartlettSphericityResult:
    """Result of Bartlett's test of sphericity (H0: R = I_p)."""

    statistic: float
    degrees_of_freedom: int
    p_value: float


@dataclass(frozen=True)
class KMOResult:
    """Kaiser-Meyer-Olkin (KMO) measure of sampling adequacy."""

    overall: float
    per_variable: np.ndarray


def likelihood_ratio_test(
    sample_cov: np.ndarray,
    loadings: np.ndarray,
    specific_variances: np.ndarray,
    n_samples: int,
    bartlett_correction: bool = True,
) -> LikelihoodRatioTestResult:
    """Test H0: Sigma = L L^T + Psi against an unrestricted positive definite Sigma.

    Computes the likelihood ratio discrepancy:
        D = ln|Sigma_hat| - ln|S_n| + tr(Sigma_hat^{-1} S_n) - p
    and scales by Bartlett's finite-sample correction factor:
        c = n - 1 - (2p + 4m + 5) / 6   (if bartlett_correction=True else n).

    Under H0, T = c * D converges in distribution to chi^2_nu with
        nu = ((p - m)^2 - p - m) / 2.
    """
    S = np.asarray(sample_cov, dtype=float)
    L = np.asarray(loadings, dtype=float)
    psi = np.asarray(specific_variances, dtype=float)
    p, m = L.shape

    df = ((p - m) ** 2 - p - m) // 2
    if df <= 0:
        raise ValueError(
            f"Degrees of freedom must be positive for the LRT; got nu={df} for p={p}, m={m}."
        )

    sigma_hat = L @ L.T + np.diag(psi)
    sign_s, logdet_s = np.linalg.slogdet(S)
    sign_sig, logdet_sig = np.linalg.slogdet(sigma_hat)
    if sign_s <= 0 or sign_sig <= 0:
        raise ValueError("Both S_n and Sigma_hat must be positive definite for the LRT.")

    trace_term = float(np.trace(linalg.solve(sigma_hat, S, assume_a="pos")))
    discrepancy = max(0.0, float(logdet_sig - logdet_s + trace_term - p))

    scale = (
        n_samples - 1.0 - (2.0 * p + 4.0 * m + 5.0) / 6.0
        if bartlett_correction
        else float(n_samples)
    )
    if scale <= 0.0:
        raise ValueError(f"Sample size n={n_samples} is too small for Bartlett correction.")

    stat = scale * discrepancy
    p_value = float(stats.chi2.sf(stat, df))
    return LikelihoodRatioTestResult(
        n_factors=m,
        degrees_of_freedom=df,
        statistic=float(stat),
        p_value=p_value,
        bartlett_corrected=bartlett_correction,
    )


def bartlett_sphericity_test(X: np.ndarray) -> BartlettSphericityResult:
    """Run Bartlett's test of sphericity for H0: correlation matrix R = I_p."""
    data = np.asarray(X, dtype=float)
    n, p = data.shape
    R = np.corrcoef(data, rowvar=False)
    sign, logdet_r = np.linalg.slogdet(R)
    if sign <= 0:
        raise ValueError("Correlation matrix must be positive definite.")

    df = p * (p - 1) // 2
    stat = -(n - 1.0 - (2.0 * p + 5.0) / 6.0) * float(logdet_r)
    stat = max(0.0, stat)
    p_value = float(stats.chi2.sf(stat, df))
    return BartlettSphericityResult(statistic=stat, degrees_of_freedom=df, p_value=p_value)


def kaiser_meyer_olkin(X: np.ndarray) -> KMOResult:
    """Compute the Kaiser-Meyer-Olkin (KMO) measure of sampling adequacy."""
    data = np.asarray(X, dtype=float)
    R = np.corrcoef(data, rowvar=False)
    precision = linalg.inv(R)
    diag_prec = np.sqrt(np.diag(precision))
    partial_corr = -precision / np.outer(diag_prec, diag_prec)
    np.fill_diagonal(partial_corr, 0.0)

    R_off = R.copy()
    np.fill_diagonal(R_off, 0.0)

    r_sq = R_off**2
    p_sq = partial_corr**2

    num_per_var = np.sum(r_sq, axis=1)
    den_per_var = num_per_var + np.sum(p_sq, axis=1)
    per_var = num_per_var / den_per_var
    overall = float(np.sum(r_sq) / (np.sum(r_sq) + np.sum(p_sq)))
    return KMOResult(overall=overall, per_variable=per_var)


def tucker_congruence(
    loadings_est: np.ndarray, loadings_true: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align estimated loadings to reference loadings and compute Tucker's congruence phi.

    Finds the optimal column permutation and sign flips maximizing sum of column
    cosine similarities:
        phi_j = (l_est_j^T l_true_j) / (||l_est_j|| ||l_true_j||).

    Returns
    -------
    aligned_loadings : np.ndarray
        Permuted and sign-aligned copy of loadings_est matching loadings_true columns.
    congruences : np.ndarray
        Per-factor Tucker congruence coefficients in [0, 1].
    permutation : np.ndarray
        Column index mapping applied to loadings_est.
    """
    L_est = np.asarray(loadings_est, dtype=float)
    L_true = np.asarray(loadings_true, dtype=float)
    if L_est.shape != L_true.shape:
        raise ValueError(f"Shape mismatch: {L_est.shape} vs {L_true.shape}.")

    m = L_true.shape[1]
    norm_est = np.linalg.norm(L_est, axis=0)
    norm_true = np.linalg.norm(L_true, axis=0)
    cos_matrix = (L_true.T @ L_est) / np.outer(norm_true, norm_est)

    # Solve maximum weight bipartite matching on |cos_matrix|
    row_ind, col_ind = optimize.linear_sum_assignment(-np.abs(cos_matrix))
    order = np.empty(m, dtype=int)
    order[row_ind] = col_ind

    aligned = L_est[:, order].copy()
    congruences = np.empty(m, dtype=float)
    for j in range(m):
        sim = cos_matrix[j, order[j]]
        if sim < 0.0:
            aligned[:, j] *= -1.0
            sim = -sim
        congruences[j] = float(sim)

    return aligned, congruences, order
