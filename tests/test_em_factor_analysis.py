"""Mathematical and algorithmic tests for EM and Principal Component Factor Analysis."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import linalg, stats

from factor_analysis import (
    FactorAnalysisEM,
    PrincipalComponentFA,
    gaussian_log_likelihood,
    generate_factor_data,
    tucker_congruence,
)


class TestFactorAnalysisEstimators(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = generate_factor_data(n_samples=600, random_state=15)
        self.X = self.dataset.observations.to_numpy(dtype=float)

    def test_woodbury_matches_direct_gaussian_log_likelihood(self) -> None:
        X = self.X
        n, p = X.shape
        centered = X - X.mean(axis=0)
        S = (centered.T @ centered) / n
        L = self.dataset.loadings_true
        psi = self.dataset.specific_variances_true
        sigma = L @ L.T + np.diag(psi)

        ll_woodbury = gaussian_log_likelihood(S, L, psi, n)
        ll_direct = float(
            np.sum(stats.multivariate_normal.logpdf(centered, mean=np.zeros(p), cov=sigma))
        )
        self.assertAlmostEqual(ll_woodbury, ll_direct, places=8)

    def test_e_step_woodbury_matches_direct_projection(self) -> None:
        L = self.dataset.loadings_true
        psi = self.dataset.specific_variances_true
        centered = self.X - self.X.mean(axis=0)
        S = (centered.T @ centered) / len(self.X)

        V, beta, C_xf, C_ff = FactorAnalysisEM._e_step_moments(S, L, psi)

        sigma = L @ L.T + np.diag(psi)
        beta_direct = L.T @ linalg.inv(sigma)
        V_direct = np.eye(L.shape[1]) - beta_direct @ L

        np.testing.assert_allclose(beta, beta_direct, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(V, V_direct, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(C_xf, S @ beta_direct.T, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            C_ff, V_direct + beta_direct @ S @ beta_direct.T, rtol=1e-10, atol=1e-12
        )

    def test_em_log_likelihood_monotone_and_initialization_consistent(self) -> None:
        em_pc = FactorAnalysisEM(n_factors=3, max_iter=1000, tol=1e-10, init="pc").fit(self.X)
        em_rand = FactorAnalysisEM(
            n_factors=3, max_iter=1000, tol=1e-10, init="random", random_state=99
        ).fit(self.X)

        for model in (em_pc, em_rand):
            self.assertTrue(model.converged_)
            diffs = np.diff(model.log_likelihood_history_)
            self.assertTrue(
                np.all(diffs >= -1e-8),
                msg=f"Non-monotonic log-likelihood step detected: min diff = {diffs.min()}",
            )

        self.assertAlmostEqual(em_pc.log_likelihood_, em_rand.log_likelihood_, places=4)
        np.testing.assert_allclose(
            em_pc.reconstructed_covariance(),
            em_rand.reconstructed_covariance(),
            rtol=1e-3,
            atol=1e-3,
        )

    def test_em_first_order_mle_stationarity(self) -> None:
        em = FactorAnalysisEM(n_factors=3, max_iter=2000, tol=1e-12, init="pc").fit(self.X)
        self.assertTrue(em.converged_)
        S = em.sample_cov_
        sigma_hat = em.reconstructed_covariance()
        p = S.shape[0]

        # At interior MLE: diag(Sigma_hat) = diag(S_n) and tr(Sigma_hat^{-1} S_n) = p
        np.testing.assert_allclose(np.diag(sigma_hat), np.diag(S), rtol=1e-5, atol=1e-5)
        trace_val = float(np.trace(linalg.solve(sigma_hat, S, assume_a="pos")))
        self.assertAlmostEqual(trace_val, float(p), places=4)

        # Score equation with respect to L: Sigma^{-1} (S - Sigma) Sigma^{-1} L = 0
        sigma_inv = linalg.inv(sigma_hat)
        grad_L = sigma_inv @ (S - sigma_hat) @ sigma_inv @ em.loadings_
        self.assertLess(float(np.max(np.abs(grad_L))), 1e-4)

    def test_em_mle_scale_invariance_vs_pc_non_invariance(self) -> None:
        scales = np.array([0.5, 2.0, 3.5, 0.25, 4.0, 1.5, 0.8, 2.5, 0.4])
        X_scaled = self.X * scales[None, :]

        em_orig = FactorAnalysisEM(n_factors=3, max_iter=2000, tol=1e-11, init="pc").fit(self.X)
        em_scaled = FactorAnalysisEM(n_factors=3, max_iter=2000, tol=1e-11, init="pc").fit(X_scaled)

        # MLE is scale-invariant: Sigma_hat' = D Sigma_hat D, Psi_hat' = D^2 Psi_hat
        expected_common = (scales[:, None] * (em_orig.loadings_ @ em_orig.loadings_.T)) * scales[
            None, :
        ]
        actual_common = em_scaled.loadings_ @ em_scaled.loadings_.T
        np.testing.assert_allclose(actual_common, expected_common, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(
            em_scaled.specific_variances_,
            (scales**2) * em_orig.specific_variances_,
            rtol=1e-3,
            atol=1e-3,
        )

        # Unstandardized Principal Component FA is NOT scale-invariant
        pc_orig = PrincipalComponentFA(n_factors=3, use_correlation=False).fit(self.X)
        pc_scaled = PrincipalComponentFA(n_factors=3, use_correlation=False).fit(X_scaled)
        rel_diff = np.linalg.norm(
            pc_scaled.specific_variances_ - (scales**2) * pc_orig.specific_variances_
        ) / np.linalg.norm((scales**2) * pc_orig.specific_variances_)
        self.assertGreater(rel_diff, 0.05)

    def test_em_matches_scikit_learn_reference(self) -> None:
        try:
            from sklearn.decomposition import FactorAnalysis as SklearnFA
        except ImportError:
            self.skipTest("scikit-learn not installed")

        em = FactorAnalysisEM(n_factors=3, max_iter=2000, tol=1e-11, init="pc").fit(self.X)
        sk = SklearnFA(n_components=3, tol=1e-10, max_iter=2000, svd_method="lapack").fit(self.X)

        sk_ll = float(sk.score(self.X) * len(self.X))
        self.assertAlmostEqual(em.log_likelihood_, sk_ll, places=2)
        np.testing.assert_allclose(
            em.reconstructed_covariance(), sk.get_covariance(), rtol=1e-3, atol=1e-2
        )
        np.testing.assert_allclose(em.specific_variances_, sk.noise_variance_, rtol=1e-3, atol=1e-2)

    def test_em_recovers_ground_truth_structure(self) -> None:
        large_ds = generate_factor_data(n_samples=2500, random_state=123)
        X_large = large_ds.observations.to_numpy(dtype=float)

        em = FactorAnalysisEM(n_factors=3, max_iter=1500, tol=1e-10, init="pc").fit(X_large)
        rot = em.rotate(method="varimax", normalize=True)
        _, congruences, _ = tucker_congruence(rot.loadings, large_ds.loadings_true)

        self.assertGreater(float(np.min(congruences)), 0.99)
        rel_cov_err = np.linalg.norm(
            em.reconstructed_covariance() - large_ds.population_covariance, ord="fro"
        ) / np.linalg.norm(large_ds.population_covariance, ord="fro")
        self.assertLess(rel_cov_err, 0.06)

    def test_pc_fa_properties_and_correlation_mode(self) -> None:
        pc_cov = PrincipalComponentFA(n_factors=3, use_correlation=False).fit(self.X)
        pc_corr = PrincipalComponentFA(n_factors=3, use_correlation=True).fit(self.X)

        np.testing.assert_allclose(
            pc_cov.communalities_ + pc_cov.specific_variances_,
            np.diag(pc_cov.sample_cov_),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            np.diag(pc_corr.sample_cov_), np.ones(self.X.shape[1]), atol=1e-12
        )
        self.assertTrue(np.all(np.diff(pc_corr.eigenvalues_) <= 1e-12))

    def test_input_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            FactorAnalysisEM(n_factors=0)
        with self.assertRaises(ValueError):
            FactorAnalysisEM(n_factors=9).fit(self.X)
        with self.assertRaises(ValueError):
            PrincipalComponentFA(n_factors=9).fit(self.X)
        X_nan = self.X.copy()
        X_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            FactorAnalysisEM(n_factors=3).fit(X_nan)


if __name__ == "__main__":
    unittest.main()
