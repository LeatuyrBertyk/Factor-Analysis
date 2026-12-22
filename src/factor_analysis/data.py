"""Synthetic data generation and CSV I/O for the Orthogonal Factor Model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticFactorDataset:
    """Container for a synthetic dataset generated from an Orthogonal Factor Model."""

    observations: pd.DataFrame
    latent_factors: pd.DataFrame
    loadings_true: np.ndarray
    specific_variances_true: np.ndarray
    mean_true: np.ndarray
    feature_names: tuple[str, ...]
    factor_names: tuple[str, ...]

    @property
    def population_covariance(self) -> np.ndarray:
        """True population covariance matrix Sigma = L L^T + Psi."""
        return self.loadings_true @ self.loadings_true.T + np.diag(self.specific_variances_true)

    @property
    def communalities_true(self) -> np.ndarray:
        """True communalities h_i^2 = sum_j l_ij^2."""
        return np.sum(self.loadings_true**2, axis=1)


def default_academic_parameters() -> dict[str, object]:
    """Return ground-truth parameters for a 9-variable, 3-factor academic dataset.

    Observed variables span three latent cognitive domains:
    - Quantitative reasoning (Calculus, Linear Algebra, Probability)
    - Verbal comprehension (Reading, Essay Writing, Vocabulary)
    - Spatial reasoning (Geometry, Mechanical Design, Visual Puzzles)

    Variables are given heterogeneous scales to mirror realistic educational tests
    and to highlight the scale-invariance advantage of Maximum Likelihood over
    unstandardized Principal Component factor extraction.
    """
    feature_names = (
        "calculus",
        "linear_algebra",
        "probability",
        "reading_comprehension",
        "essay_writing",
        "vocabulary",
        "geometry",
        "mechanical_design",
        "visual_puzzles",
    )
    factor_names = ("quantitative", "verbal", "spatial")

    # Standardized-scale loadings before variable scaling
    loadings_std = np.array(
        [
            [0.86, 0.08, 0.14],  # calculus
            [0.84, 0.05, 0.22],  # linear_algebra
            [0.80, 0.15, 0.06],  # probability
            [0.10, 0.87, 0.05],  # reading_comprehension
            [0.06, 0.84, 0.08],  # essay_writing
            [0.12, 0.81, 0.04],  # vocabulary
            [0.24, 0.05, 0.82],  # geometry
            [0.10, 0.04, 0.85],  # mechanical_design
            [0.12, 0.08, 0.83],  # visual_puzzles
        ],
        dtype=float,
    )

    # Heterogeneous standard deviations across test scales
    scales = np.array([12.0, 11.0, 10.5, 9.5, 10.0, 8.5, 11.5, 13.0, 9.0], dtype=float)
    loadings_true = loadings_std * scales[:, None]

    # Unique variances chosen so total variance equals scales^2
    communalities_std = np.sum(loadings_std**2, axis=1)
    specific_variances_true = (1.0 - communalities_std) * (scales**2)

    mean_true = np.array([72.0, 70.0, 68.5, 76.0, 74.0, 78.0, 71.0, 69.0, 75.0], dtype=float)

    return {
        "feature_names": feature_names,
        "factor_names": factor_names,
        "loadings": loadings_true,
        "specific_variances": specific_variances_true,
        "mean": mean_true,
    }


def generate_factor_data(
    n_samples: int = 600,
    loadings: np.ndarray | None = None,
    specific_variances: np.ndarray | None = None,
    mean: np.ndarray | None = None,
    feature_names: tuple[str, ...] | list[str] | None = None,
    factor_names: tuple[str, ...] | list[str] | None = None,
    random_state: int | np.random.Generator | None = 42,
) -> SyntheticFactorDataset:
    """Generate i.i.d. observations from the Gaussian Orthogonal Factor Model.

    Samples:
        f_k ~ N_m(0, I_m)
        eps_k ~ N_p(0, diag(psi_1, ..., psi_p))
        x_k = mu + L f_k + eps_k
    """
    if n_samples < 2:
        raise ValueError(f"n_samples must be at least 2, got {n_samples}.")

    defaults = default_academic_parameters()
    L = np.asarray(defaults["loadings"] if loadings is None else loadings, dtype=float)
    if L.ndim != 2:
        raise ValueError(f"loadings must be a 2D array, got shape {L.shape}.")

    p, m = L.shape
    if m >= p:
        raise ValueError(f"Number of factors m={m} must be strictly less than p={p}.")

    if specific_variances is None:
        if loadings is None:
            psi = np.asarray(defaults["specific_variances"], dtype=float)
        else:
            psi = np.full(p, 0.25, dtype=float)
    else:
        psi = np.asarray(specific_variances, dtype=float)

    if psi.shape != (p,) or np.any(psi <= 0):
        raise ValueError("specific_variances must be a 1D array of length p with positive entries.")

    if mean is None:
        if loadings is None:
            mu = np.asarray(defaults["mean"], dtype=float)
        else:
            mu = np.zeros(p, dtype=float)
    else:
        mu = np.asarray(mean, dtype=float)

    if mu.shape != (p,):
        raise ValueError(f"mean must have shape ({p},), got {mu.shape}.")

    if feature_names is None:
        if loadings is None:
            f_cols = tuple(defaults["feature_names"])  # type: ignore[arg-type]
        else:
            f_cols = tuple(f"x_{i + 1}" for i in range(p))
    else:
        f_cols = tuple(feature_names)
        if len(f_cols) != p:
            raise ValueError(f"Expected {p} feature names, got {len(f_cols)}.")

    if factor_names is None:
        if loadings is None:
            z_cols = tuple(defaults["factor_names"])  # type: ignore[arg-type]
        else:
            z_cols = tuple(f"factor_{j + 1}" for j in range(m))
    else:
        z_cols = tuple(factor_names)
        if len(z_cols) != m:
            raise ValueError(f"Expected {m} factor names, got {len(z_cols)}.")

    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )

    factors = rng.standard_normal(size=(n_samples, m))
    noise = rng.normal(loc=0.0, scale=np.sqrt(psi), size=(n_samples, p))
    observations = mu[None, :] + factors @ L.T + noise

    obs_df = pd.DataFrame(observations, columns=list(f_cols))
    obs_df.index.name = "student_id"
    fac_df = pd.DataFrame(factors, columns=list(z_cols))
    fac_df.index.name = "student_id"

    return SyntheticFactorDataset(
        observations=obs_df,
        latent_factors=fac_df,
        loadings_true=L.copy(),
        specific_variances_true=psi.copy(),
        mean_true=mu.copy(),
        feature_names=f_cols,
        factor_names=z_cols,
    )


def save_dataset_csv(
    dataset: SyntheticFactorDataset,
    csv_path: str | Path,
    metadata_path: str | Path | None = None,
    decimals: int = 4,
) -> Path:
    """Save observed variables to CSV and optionally write ground-truth metadata as JSON."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    dataset.observations.round(decimals).to_csv(target, index=False)

    if metadata_path is not None:
        meta_file = Path(metadata_path)
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_samples": int(len(dataset.observations)),
            "n_features": int(len(dataset.feature_names)),
            "n_factors": int(len(dataset.factor_names)),
            "feature_names": list(dataset.feature_names),
            "factor_names": list(dataset.factor_names),
            "mean_true": dataset.mean_true.tolist(),
            "specific_variances_true": dataset.specific_variances_true.tolist(),
            "loadings_true": dataset.loadings_true.tolist(),
        }
        meta_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return target


def load_dataset_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load an observed multivariate dataset from a CSV file."""
    return pd.read_csv(Path(csv_path))
