"""Orthogonal factor rotation methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RotationResult:
    """Result of an orthogonal factor rotation."""

    loadings: np.ndarray
    rotation_matrix: np.ndarray
    n_iter: int
    converged: bool
    criterion_value: float


def _varimax_objective(loadings: np.ndarray, gamma: float = 1.0) -> float:
    """Evaluate the raw orthomax/varimax variance objective."""
    p = loadings.shape[0]
    sq = loadings**2
    col_means = np.mean(sq, axis=0)
    return float(np.sum(sq**2) - (gamma / p) * np.sum((np.sum(sq, axis=0)) ** 2)) / p + float(
        0.0 * np.sum(col_means)
    )


def varimax_rotation(
    loadings: np.ndarray,
    gamma: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-9,
    normalize: bool = True,
) -> RotationResult:
    """Compute an orthogonal Varimax (or general orthomax) rotation of factor loadings.

    Finds an orthogonal matrix T (T^T T = I_m) maximizing the orthomax criterion
    (gamma = 1.0 corresponds to Kaiser's Varimax, gamma = 0.0 to Quartimax):

        V(L*) = (1 / p) sum_{j=1}^m [ sum_{i=1}^p (l*_{ij})^4
                                      - (gamma / p) (sum_{i=1}^p (l*_{ij})^2)^2 ]

    Parameters
    ----------
    loadings : np.ndarray of shape (p, m)
        Unrotated factor loading matrix L.
    gamma : float, default=1.0
        Orthomax parameter (1.0 for Varimax, 0.0 for Quartimax).
    max_iter : int, default=500
        Maximum number of SVD-based orthogonal projection iterations.
    tol : float, default=1e-9
        Convergence threshold on relative change of singular value sum.
    normalize : bool, default=True
        Whether to apply Kaiser normalization (unit-length rows) during rotation.
    """
    L = np.asarray(loadings, dtype=float)
    if L.ndim != 2:
        raise ValueError(f"loadings must be 2D, got shape {L.shape}.")

    p, m = L.shape
    if m == 1:
        sign = 1.0 if L[int(np.argmax(np.abs(L[:, 0]))), 0] >= 0 else -1.0
        R = np.array([[sign]], dtype=float)
        L_rot = L @ R
        return RotationResult(
            loadings=L_rot,
            rotation_matrix=R,
            n_iter=0,
            converged=True,
            criterion_value=_varimax_objective(L_rot, gamma=gamma),
        )

    if normalize:
        row_norms = np.sqrt(np.sum(L**2, axis=1, keepdims=True))
        safe_norms = np.where(row_norms > 0.0, row_norms, 1.0)
        A = L / safe_norms
    else:
        A = L.copy()
        safe_norms = np.ones((p, 1), dtype=float)

    R = np.eye(m, dtype=float)
    prev_d = 0.0
    converged = False
    n_iter = 0

    for iteration in range(1, max_iter + 1):
        n_iter = iteration
        B = A @ R
        B_sq = B**2
        # Gradient of orthomax objective with respect to B (up to constant factor 4)
        G = B * (B_sq - (gamma / p) * np.sum(B_sq, axis=0, keepdims=True))
        u, s, vt = np.linalg.svd(A.T @ G)
        R = u @ vt
        d = float(np.sum(s))
        if prev_d > 0.0 and abs(d - prev_d) <= tol * max(1.0, abs(prev_d)):
            converged = True
            break
        prev_d = d

    L_rot = (A @ R) * safe_norms

    # Canonicalize column ordering (descending sum of squared loadings) and signs
    ss_loadings = np.sum(L_rot**2, axis=0)
    order = np.argsort(ss_loadings)[::-1]
    L_rot = L_rot[:, order]
    R = R[:, order]

    signs = np.ones(m, dtype=float)
    for j in range(m):
        idx = int(np.argmax(np.abs(L_rot[:, j])))
        if L_rot[idx, j] < 0.0:
            signs[j] = -1.0
    L_rot = L_rot * signs[None, :]
    R = R * signs[None, :]

    return RotationResult(
        loadings=L_rot,
        rotation_matrix=R,
        n_iter=n_iter,
        converged=converged,
        criterion_value=_varimax_objective(L_rot, gamma=gamma),
    )
