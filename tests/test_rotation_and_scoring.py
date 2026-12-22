"""Tests for orthogonal Varimax rotation and factor scoring methods."""

from __future__ import annotations

import unittest

import numpy as np

from factor_analysis import (
    FactorAnalysisEM,
    bartlett_wls_scores,
    generate_factor_data,
    thomson_regression_scores,
    varimax_rotation,
)


class TestRotationAndScoring(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = generate_factor_data(n_samples=600, random_state=15)
        self.X = self.dataset.observations.to_numpy(dtype=float)
        self.em = FactorAnalysisEM(n_factors=3, max_iter=1000, tol=1e-10).fit(self.X)

    def test_varimax_orthogonality_and_invariance(self) -> None:
        L = self.em.loadings_
        res = varimax_rotation(L, normalize=True)

        self.assertTrue(res.converged)
        T = res.rotation_matrix
        m = L.shape[1]

        # T is orthogonal: T^T T = T T^T = I_m
        np.testing.assert_allclose(T.T @ T, np.eye(m), atol=1e-12)
        np.testing.assert_allclose(T @ T.T, np.eye(m), atol=1e-12)

        # Rotated loadings satisfy L* = L T and preserve L L^T and communalities
        np.testing.assert_allclose(res.loadings, L @ T, atol=1e-12)
        np.testing.assert_allclose(res.loadings @ res.loadings.T, L @ L.T, atol=1e-10)
        np.testing.assert_allclose(
            np.sum(res.loadings**2, axis=1), np.sum(L**2, axis=1), atol=1e-10
        )

        # Varimax objective strictly improves on normalized unrotated loadings
        res_unnorm = varimax_rotation(L, normalize=False)
        p = L.shape[0]
        raw_obj_before = float(np.sum(L**4) - (1.0 / p) * np.sum(np.sum(L**2, axis=0) ** 2)) / p
        self.assertGreater(res_unnorm.criterion_value, raw_obj_before)

    def test_varimax_single_factor_edge_case(self) -> None:
        L1 = self.em.loadings_[:, :1]
        res = varimax_rotation(L1)
        self.assertTrue(res.converged)
        self.assertEqual(res.loadings.shape, L1.shape)
        np.testing.assert_allclose(res.loadings @ res.loadings.T, L1 @ L1.T, atol=1e-12)

    def test_thomson_matches_estep_posterior_mean(self) -> None:
        centered = self.X - self.em.mean_
        scores = thomson_regression_scores(centered, self.em.loadings_, self.em.specific_variances_)
        expected = centered @ self.em.beta_.T
        np.testing.assert_allclose(scores, expected, rtol=1e-12, atol=1e-12)

    def test_bartlett_conditional_unbiasedness_vs_thomson_shrinkage(self) -> None:
        L = self.dataset.loadings_true
        psi = self.dataset.specific_variances_true
        F_true = self.dataset.latent_factors.to_numpy(dtype=float)

        # Noiseless observations X_centered = F L^T
        X_noiseless = F_true @ L.T
        F_bartlett = bartlett_wls_scores(X_noiseless, L, psi)
        F_thomson = thomson_regression_scores(X_noiseless, L, psi)

        # Bartlett WLS is conditionally unbiased -> exact recovery when noise = 0
        np.testing.assert_allclose(F_bartlett, F_true, rtol=1e-11, atol=1e-11)

        # Thomson regression shrinks toward the prior mean 0
        self.assertLess(
            float(np.linalg.norm(F_thomson)),
            float(np.linalg.norm(F_true)),
        )

    def test_factor_score_recovery_on_noisy_data(self) -> None:
        L = self.dataset.loadings_true
        psi = self.dataset.specific_variances_true
        F_true = self.dataset.latent_factors.to_numpy(dtype=float)
        centered = self.X - self.dataset.mean_true

        F_reg = thomson_regression_scores(centered, L, psi)
        F_wls = bartlett_wls_scores(centered, L, psi)

        for j in range(L.shape[1]):
            corr_reg = float(np.corrcoef(F_reg[:, j], F_true[:, j])[0, 1])
            corr_wls = float(np.corrcoef(F_wls[:, j], F_true[:, j])[0, 1])
            self.assertGreater(corr_reg, 0.90)
            self.assertGreater(corr_wls, 0.90)

        # Thomson minimizes MSE relative to Bartlett under Gaussian prior
        mse_reg = float(np.mean((F_reg - F_true) ** 2))
        mse_wls = float(np.mean((F_wls - F_true) ** 2))
        self.assertLess(mse_reg, mse_wls)


if __name__ == "__main__":
    unittest.main()
