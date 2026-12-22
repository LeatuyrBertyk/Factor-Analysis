"""Factor scoring estimators (Thomson regression and Bartlett WLS)."""

from __future__ import annotations

import numpy as np
from scipy import linalg


def _validate_inputs(
    X_centered: np.ndarray, loadings: np.ndarray, specific_variances: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X_centered, dtype=float)
    L = np.asarray(loadings, dtype=float)
    psi = np.asarray(specific_variances, dtype=float)

    if X.ndim != 2:
        raise ValueError(f"X_centered must be 2D, got shape {X.shape}.")
    if L.ndim != 2:
        raise ValueError(f"loadings must be 2D, got shape {L.shape}.")
    p, m = L.shape
    if X.shape[1] != p:
        raise ValueError(f"X_centered has {X.shape[1]} features, expected {p}.")
    if psi.shape != (p,) or np.any(psi <= 0.0):
        raise ValueError("specific_variances must be a 1D positive array of length p.")
    if m < 1:
        raise ValueError("loadings must have at least one factor column.")
    return X, L, psi


def thomson_regression_scores(
    X_centered: np.ndarray,
    loadings: np.ndarray,
    specific_variances: np.ndarray,
) -> np.ndarray:
    """Compute Thomson's regression factor scores (posterior mean E[f_k | x_k]).

    Uses the Woodbury form for numerical stability:
        beta = (I_m + L^T Psi^{-1} L)^{-1} L^T Psi^{-1}
        F_hat = X_centered @ beta^T
    """
    X, L, psi = _validate_inputs(X_centered, loadings, specific_variances)
    m = L.shape[1]
    inv_psi_L = L / psi[:, None]
    M = np.eye(m, dtype=float) + L.T @ inv_psi_L
    # beta = M^{-1} (Psi^{-1} L)^T
    beta = linalg.solve(M, inv_psi_L.T, assume_a="pos")
    return X @ beta.T


def bartlett_wls_scores(
    X_centered: np.ndarray,
    loadings: np.ndarray,
    specific_variances: np.ndarray,
) -> np.ndarray:
    """Compute Bartlett's Weighted Least Squares (unbiased) factor scores.

    Minimizes (x_k - mu - L f_k)^T Psi^{-1} (x_k - mu - L f_k) with respect to f_k:
        W = (L^T Psi^{-1} L)^{-1} L^T Psi^{-1}
        F_hat = X_centered @ W^T
    """
    X, L, psi = _validate_inputs(X_centered, loadings, specific_variances)
    inv_psi_L = L / psi[:, None]
    gram = L.T @ inv_psi_L
    try:
        weights = linalg.solve(gram, inv_psi_L.T, assume_a="pos")
    except linalg.LinAlgError:
        weights = np.linalg.pinv(gram) @ inv_psi_L.T
    return X @ weights.T
