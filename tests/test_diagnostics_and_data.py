"""Tests for diagnostics, hypothesis tests, and synthetic CSV dataset I/O."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from factor_analysis import (
    FactorAnalysisEM,
    bartlett_sphericity_test,
    generate_factor_data,
    kaiser_meyer_olkin,
    likelihood_ratio_test,
    load_dataset_csv,
    save_dataset_csv,
    tucker_congruence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestDiagnosticsAndData(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = generate_factor_data(n_samples=600, random_state=15)
        self.X = self.dataset.observations.to_numpy(dtype=float)

    def test_lrt_degrees_of_freedom_and_model_selection(self) -> None:
        n = len(self.X)

        em_1 = FactorAnalysisEM(n_factors=1, tol=1e-10).fit(self.X)
        lrt_1 = likelihood_ratio_test(em_1.sample_cov_, em_1.loadings_, em_1.specific_variances_, n)
        self.assertEqual(lrt_1.degrees_of_freedom, 27)
        self.assertLess(lrt_1.p_value, 1e-10)

        em_2 = FactorAnalysisEM(n_factors=2, tol=1e-10).fit(self.X)
        lrt_2 = likelihood_ratio_test(em_2.sample_cov_, em_2.loadings_, em_2.specific_variances_, n)
        self.assertEqual(lrt_2.degrees_of_freedom, 19)
        self.assertLess(lrt_2.p_value, 1e-10)

        em_3 = FactorAnalysisEM(n_factors=3, tol=1e-10).fit(self.X)
        lrt_3 = likelihood_ratio_test(em_3.sample_cov_, em_3.loadings_, em_3.specific_variances_, n)
        self.assertEqual(lrt_3.degrees_of_freedom, 12)
        self.assertGreater(lrt_3.p_value, 0.05)

        # For p=9, m=6 gives df = ((9-6)^2 - 9 - 6) / 2 = -3 <= 0 -> ValueError
        em_6 = FactorAnalysisEM(n_factors=6, max_iter=50).fit(self.X)
        with self.assertRaises(ValueError):
            likelihood_ratio_test(em_6.sample_cov_, em_6.loadings_, em_6.specific_variances_, n)

    def test_bartlett_sphericity_and_kmo_discriminate_noise_vs_factors(self) -> None:
        kmo_struct = kaiser_meyer_olkin(self.X)
        bart_struct = bartlett_sphericity_test(self.X)
        self.assertGreater(kmo_struct.overall, 0.70)
        self.assertTrue(np.all(kmo_struct.per_variable > 0.65))
        self.assertLess(bart_struct.p_value, 1e-100)

        rng = np.random.default_rng(7)
        X_noise = rng.standard_normal(size=(600, 9))
        kmo_noise = kaiser_meyer_olkin(X_noise)
        bart_noise = bartlett_sphericity_test(X_noise)
        self.assertLess(kmo_noise.overall, 0.58)
        self.assertGreater(bart_noise.p_value, 0.01)

    def test_tucker_congruence_permutation_and_sign_invariance(self) -> None:
        L = self.dataset.loadings_true
        L_permuted = L[:, [2, 0, 1]] * np.array([-1.0, 1.0, -1.0])[None, :]

        aligned, congruences, _ = tucker_congruence(L_permuted, L)
        np.testing.assert_allclose(congruences, np.ones(3), atol=1e-12)
        np.testing.assert_allclose(aligned, L, atol=1e-12)

    def test_csv_generation_reproducibility_and_roundtrip(self) -> None:
        ds_a = generate_factor_data(n_samples=120, random_state=77)
        ds_b = generate_factor_data(n_samples=120, random_state=77)
        np.testing.assert_allclose(ds_a.observations.to_numpy(), ds_b.observations.to_numpy())

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            meta_path = Path(tmpdir) / "meta.json"
            save_dataset_csv(ds_a, csv_path, metadata_path=meta_path, decimals=6)

            loaded = load_dataset_csv(csv_path)
            self.assertEqual(loaded.shape, (120, 9))
            self.assertEqual(list(loaded.columns), list(ds_a.feature_names))
            np.testing.assert_allclose(loaded.to_numpy(), ds_a.observations.to_numpy(), atol=1e-5)

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["n_factors"], 3)
            self.assertEqual(meta["n_features"], 9)

    def test_repository_csv_dataset_exists_and_fits_cleanly(self) -> None:
        csv_file = REPO_ROOT / "data" / "synthetic_academic_scores.csv"
        self.assertTrue(csv_file.exists(), msg="Generated CSV dataset is missing.")
        df = load_dataset_csv(csv_file)
        self.assertEqual(df.shape, (600, 9))

        em = FactorAnalysisEM(n_factors=3, tol=1e-10).fit(df.to_numpy(dtype=float))
        self.assertTrue(em.converged_)


if __name__ == "__main__":
    unittest.main()
