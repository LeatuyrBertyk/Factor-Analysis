"""End-to-end Factor Analysis pipeline, empirical validation, and figure generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from factor_analysis import (
    FactorAnalysisEM,
    PrincipalComponentFA,
    bartlett_sphericity_test,
    kaiser_meyer_olkin,
    likelihood_ratio_test,
    load_dataset_csv,
    tucker_congruence,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "synthetic_academic_scores.csv"
GROUND_TRUTH_JSON = ROOT / "data" / "ground_truth.json"
ASSETS_DIR = ROOT / "docs" / "assets"


def configure_matplotlib() -> None:
    """Apply clean publication-grade matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 200,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_em_convergence(
    em_pc: FactorAnalysisEM, em_rand: FactorAnalysisEM, output_path: Path
) -> None:
    """Plot EM log-likelihood monotonicity and convergence rate across initializations."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    h_pc = np.array(em_pc.log_likelihood_history_)
    h_rand = np.array(em_rand.log_likelihood_history_)
    ll_opt = max(h_pc[-1], h_rand[-1])

    ax = axes[0]
    ax.plot(np.arange(len(h_pc)), h_pc, lw=2.2, color="#1D4ED8", label="PC initialization")
    ax.plot(
        np.arange(len(h_rand)),
        h_rand,
        lw=2.0,
        color="#D97706",
        ls="--",
        label="Random initialization",
    )
    ax.set_xlabel("EM Iteration $t$")
    ax.set_ylabel(r"Observed Log-Likelihood $\ell(\mathbf{L}^{(t)}, \Psi^{(t)})$")
    ax.set_title("(a) Monotonic Log-Likelihood Trajectory")
    ax.grid(alpha=0.28, linestyle=":")
    ax.legend(frameon=True, facecolor="white")

    ax2 = axes[1]
    gap_pc = np.maximum(ll_opt - h_pc, 1e-13)
    gap_rand = np.maximum(ll_opt - h_rand, 1e-13)
    ax2.semilogy(np.arange(len(gap_pc)), gap_pc, lw=2.2, color="#1D4ED8", label="PC initialization")
    ax2.semilogy(
        np.arange(len(gap_rand)),
        gap_rand,
        lw=2.0,
        color="#D97706",
        ls="--",
        label="Random initialization",
    )
    ax2.set_xlabel("EM Iteration $t$")
    ax2.set_ylabel(r"Suboptimality Gap $\ell^* - \ell(\mathbf{L}^{(t)}, \Psi^{(t)})$")
    ax2.set_title("(b) Convergence Rate (Log Scale)")
    ax2.grid(alpha=0.28, linestyle=":", which="both")
    ax2.legend(frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_loadings_comparison(
    feature_names: list[str],
    factor_names: list[str],
    L_true_std: np.ndarray,
    L_unrot_std: np.ndarray,
    L_varimax_std: np.ndarray,
    congruences: np.ndarray,
    output_path: Path,
) -> None:
    """Compare standardized ground-truth, unrotated EM, and Varimax-rotated EM loadings."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.8), sharey=True)
    panels = [
        (L_true_std, "(a) Ground-Truth Loadings", [f.title() for f in factor_names]),
        (
            L_unrot_std,
            "(b) Unrotated EM Loadings",
            [f"F{j + 1}" for j in range(L_unrot_std.shape[1])],
        ),
        (
            L_varimax_std,
            f"(c) Varimax-Rotated EM (mean $\\phi$ = {np.mean(congruences):.3f})",
            [f.title() for f in factor_names],
        ),
    ]

    pretty_features = [name.replace("_", " ").title() for name in feature_names]
    im = None
    for ax, (mat, title, xlabels) in zip(axes, panels, strict=True):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.set_title(title, pad=8)
        ax.set_xticks(range(mat.shape[1]))
        ax.set_xticklabels(xlabels, rotation=15)
        ax.set_yticks(range(len(pretty_features)))
        ax.set_yticklabels(pretty_features)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                color = "white" if abs(val) > 0.55 else "#0F172A"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=color,
                    fontweight="bold",
                )

    fig.subplots_adjust(right=0.91, wspace=0.14)
    cbar_ax = fig.add_axes([0.93, 0.16, 0.018, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Standardized Factor Loading")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_selection(
    corr_eigvals: np.ndarray,
    lrt_records: list[dict[str, float]],
    output_path: Path,
) -> None:
    """Plot Scree eigenvalue spectrum and Bartlett-corrected LRT p-values across m."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

    # Panel A: Scree plot
    ax = axes[0]
    idx = np.arange(1, len(corr_eigvals) + 1)
    ax.plot(idx, corr_eigvals, marker="o", lw=2.2, color="#1D4ED8", markersize=6)
    ax.axhline(1.0, color="#DC2626", ls="--", lw=1.4, label=r"Kaiser threshold ($\lambda = 1$)")
    ax.set_xticks(idx)
    ax.set_xlabel("Component Index $j$")
    ax.set_ylabel(r"Eigenvalue $\hat{\lambda}_j$ of Correlation Matrix")
    ax.set_title("(a) Scree Plot of Sample Correlation Matrix")
    ax.grid(alpha=0.28, linestyle=":")
    ax.legend(frameon=True, facecolor="white")

    # Panel B: LRT p-values & chi-square statistic
    ax2 = axes[1]
    ms = [int(r["m"]) for r in lrt_records]
    pvals = [float(r["p_value"]) for r in lrt_records]
    stats_vals = [float(r["statistic"]) for r in lrt_records]
    bars = ax2.bar(
        ms,
        pvals,
        color=["#EF4444" if p < 0.05 else "#16A34A" for p in pvals],
        width=0.52,
        alpha=0.88,
    )
    ax2.axhline(0.05, color="#0F172A", ls="--", lw=1.3, label=r"Significance level $\alpha = 0.05$")
    ax2.set_xticks(ms)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xlabel("Number of Latent Factors $m$")
    ax2.set_ylabel("Goodness-of-Fit $p$-value")
    ax2.set_title("(b) Bartlett-Corrected Likelihood Ratio Test")
    ax2.grid(axis="y", alpha=0.28, linestyle=":")
    for bar, pval, stat in zip(bars, pvals, stats_vals, strict=True):
        text_y = max(pval + 0.03, 0.09)
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            text_y,
            f"$p={pval:.3f}$\n($T={stat:.1f}$)",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax2.legend(frameon=True, facecolor="white", loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_em_vs_pc_validation(
    feature_names: list[str],
    res_em_corr: np.ndarray,
    res_pc_corr: np.ndarray,
    psi_true_std: np.ndarray,
    psi_em_std: np.ndarray,
    psi_pc_std: np.ndarray,
    scale_factors: list[float],
    em_scale_corr_err: list[float],
    pc_scale_corr_err: list[float],
    output_path: Path,
) -> None:
    """Visualize why Principal Component extraction underperforms EM MLE."""
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2))

    short_labels = [
        "Calc",
        "LinAlg",
        "Prob",
        "Read",
        "Essay",
        "Vocab",
        "Geom",
        "Mech",
        "Visual",
    ]
    vmax = float(max(np.max(np.abs(res_em_corr)), np.max(np.abs(res_pc_corr))))

    # Panel (a): EM residual correlation heatmap
    ax0 = axes[0, 0]
    ax0.imshow(np.abs(res_em_corr), cmap="YlOrRd", vmin=0.0, vmax=vmax)
    ax0.set_title(
        f"(a) EM MLE Residual  ($\\|\\mathbf{{R}}_n - \\hat{{\\mathbf{{R}}}}\\|_F = "
        f"{np.linalg.norm(res_em_corr, 'fro'):.3f}$)",
        pad=8,
        fontsize=10,
    )
    ax0.set_xticks(range(len(short_labels)))
    ax0.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
    ax0.set_yticks(range(len(short_labels)))
    ax0.set_yticklabels(short_labels, fontsize=8.5)

    # Panel (b): PC residual correlation heatmap
    ax1 = axes[0, 1]
    im1 = ax1.imshow(np.abs(res_pc_corr), cmap="YlOrRd", vmin=0.0, vmax=vmax)
    ax1.set_title(
        f"(b) PC FA Residual  ($\\|\\mathbf{{R}}_n - \\hat{{\\mathbf{{R}}}}\\|_F = "
        f"{np.linalg.norm(res_pc_corr, 'fro'):.3f}$)",
        pad=8,
        fontsize=10,
    )
    ax1.set_xticks(range(len(short_labels)))
    ax1.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
    ax1.set_yticks(range(len(short_labels)))
    ax1.set_yticklabels(short_labels, fontsize=8.5)
    cbar = fig.colorbar(im1, ax=[ax0, ax1], fraction=0.025, pad=0.03, shrink=0.92)
    cbar.set_label(r"Absolute correlation residual $|(\mathbf{R}_n - \hat{\mathbf{R}})_{ij}|$")

    # Panel (c): Specific variance bias (standardized uniqueness psi_i / s_ii)
    ax2 = axes[1, 0]
    idx = np.arange(len(feature_names))
    w = 0.27
    ax2.bar(idx - w, psi_true_std, width=w, color="#64748B", label="Ground truth")
    ax2.bar(idx, psi_em_std, width=w, color="#1D4ED8", label="EM MLE")
    ax2.bar(idx + w, psi_pc_std, width=w, color="#DC2626", alpha=0.85, label="PC FA")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=8.5)
    ax2.set_ylabel(r"Standardized uniqueness $\psi_i / \sigma_i^2$")
    ax2.set_title("(c) Specific Variance Underestimation in PC FA", pad=8, fontsize=10)
    ax2.set_ylim(0.0, 0.44)
    ax2.grid(axis="y", alpha=0.28, linestyle=":")
    ax2.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left", ncol=3)

    # Panel (d): Scale-invariance stress test (correlation residual norm vs unit multiplier)
    ax3 = axes[1, 1]
    ax3.plot(
        scale_factors,
        em_scale_corr_err,
        marker="o",
        lw=2.3,
        color="#1D4ED8",
        label="EM MLE (scale-equivariant)",
    )
    ax3.plot(
        scale_factors,
        pc_scale_corr_err,
        marker="s",
        lw=2.3,
        ls="--",
        color="#DC2626",
        label="PC FA (scale-sensitive)",
    )
    ax3.set_xscale("log")
    ax3.set_xticks(scale_factors)
    ax3.set_xticklabels([f"{int(s)}×" for s in scale_factors])
    ax3.set_ylim(0.0, max(pc_scale_corr_err) * 1.15)
    ax3.set_xlabel("Unit multiplier $s$ applied to 2 variables")
    ax3.set_ylabel(r"Correlation residual $\|\mathbf{R}_n - \hat{\mathbf{R}}\|_F$")
    ax3.set_title("(d) Scale-Invariance Stress Test", pad=8, fontsize=10)
    ax3.grid(alpha=0.28, linestyle=":")
    ax3.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left")

    fig.subplots_adjust(hspace=0.34, wspace=0.28, right=0.88)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_matplotlib()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset_csv(DATA_CSV)
    meta = json.loads(GROUND_TRUTH_JSON.read_text(encoding="utf-8"))
    X = df.to_numpy(dtype=float)
    feature_names = list(df.columns)
    factor_names = list(meta["factor_names"])
    L_true = np.asarray(meta["loadings_true"], dtype=float)
    psi_true = np.asarray(meta["specific_variances_true"], dtype=float)

    n, p = X.shape
    m_true = L_true.shape[1]

    # 1. Sampling adequacy diagnostics
    kmo = kaiser_meyer_olkin(X)
    bartlett = bartlett_sphericity_test(X)

    # 2. Fit EM (PC init vs random init) and Principal Component FA
    em_pc = FactorAnalysisEM(n_factors=m_true, max_iter=1000, tol=1e-10, init="pc").fit(X)
    em_rand = FactorAnalysisEM(
        n_factors=m_true, max_iter=1000, tol=1e-10, init="random", random_state=7
    ).fit(X)
    pc_fa = PrincipalComponentFA(n_factors=m_true, use_correlation=False).fit(X)
    pc_corr = PrincipalComponentFA(n_factors=m_true, use_correlation=True).fit(X)

    # 3. Rotate EM and PC loadings via Varimax & align to ground truth
    rot_em = em_pc.rotate(method="varimax", normalize=True)
    rot_pc = pc_fa.rotate(method="varimax", normalize=True)
    # Standardize loadings by sample std for interpretable correlation-scale comparison
    sample_std = np.sqrt(np.diag(em_pc.sample_cov_))
    true_std = np.sqrt(np.diag(L_true @ L_true.T + np.diag(psi_true)))
    L_true_std = L_true / true_std[:, None]
    L_unrot_std = em_pc.loadings_ / sample_std[:, None]
    L_rot_std_raw = rot_em.loadings / sample_std[:, None]
    L_rot_std_aligned, congruences, perm = tucker_congruence(L_rot_std_raw, L_true_std)

    L_pc_rot_std = rot_pc.loadings / sample_std[:, None]
    _, pc_congruences, _ = tucker_congruence(L_pc_rot_std, L_true_std)

    # Covariance & correlation reconstruction error (Frobenius norm)
    sigma_true = L_true @ L_true.T + np.diag(psi_true)
    frob_em_vs_s = float(np.linalg.norm(em_pc.residual_covariance(), ord="fro"))
    frob_pc_vs_s = float(np.linalg.norm(pc_fa.residual_covariance(), ord="fro"))
    frob_em_vs_true = float(
        np.linalg.norm(em_pc.reconstructed_covariance() - sigma_true, ord="fro")
    )
    frob_pc_vs_true = float(
        np.linalg.norm(pc_fa.reconstructed_covariance() - sigma_true, ord="fro")
    )

    # Correlation-scale residuals (scale-free residual comparison)
    inv_std = np.diag(1.0 / sample_std)
    res_em_corr = inv_std @ em_pc.residual_covariance() @ inv_std
    res_pc_corr = inv_std @ pc_fa.residual_covariance() @ inv_std
    frob_em_corr = float(np.linalg.norm(res_em_corr, ord="fro"))
    frob_pc_corr = float(np.linalg.norm(res_pc_corr, ord="fro"))

    # Specific variance accuracy (standardized uniqueness psi_i / s_ii)
    psi_true_std = psi_true / (true_std**2)
    psi_em_std = em_pc.specific_variances_ / (sample_std**2)
    psi_pc_std = pc_fa.specific_variances_ / (sample_std**2)
    psi_mae_em = float(np.mean(np.abs(psi_em_std - psi_true_std)))
    psi_mae_pc = float(np.mean(np.abs(psi_pc_std - psi_true_std)))
    psi_bias_em = float(np.mean(psi_em_std - psi_true_std))
    psi_bias_pc = float(np.mean(psi_pc_std - psi_true_std))

    # Goodness-of-fit LRT discrepancy at m = 3 for EM vs PC
    lrt_em_3 = likelihood_ratio_test(
        em_pc.sample_cov_, em_pc.loadings_, em_pc.specific_variances_, n
    )
    lrt_pc_3 = likelihood_ratio_test(
        pc_fa.sample_cov_, pc_fa.loadings_, pc_fa.specific_variances_, n
    )

    # Scale-invariance stress test: rescale two variables (vocabulary & probability)
    scale_factors = [1.0, 2.0, 5.0, 10.0, 20.0]
    em_scale_corr_err: list[float] = []
    pc_scale_corr_err: list[float] = []
    for s in scale_factors:
        mult = np.ones(p, dtype=float)
        mult[2] = s  # probability
        mult[5] = s  # vocabulary
        X_s = X * mult[None, :]
        inv_std_s = np.diag(1.0 / (sample_std * mult))

        em_s = FactorAnalysisEM(n_factors=m_true, max_iter=1500, tol=1e-10, init="pc").fit(X_s)
        pc_s = PrincipalComponentFA(n_factors=m_true, use_correlation=False).fit(X_s)

        err_em = float(np.linalg.norm(inv_std_s @ em_s.residual_covariance() @ inv_std_s, "fro"))
        err_pc = float(np.linalg.norm(inv_std_s @ pc_s.residual_covariance() @ inv_std_s, "fro"))
        em_scale_corr_err.append(err_em)
        pc_scale_corr_err.append(err_pc)

    # 4. Model selection across m = 1, 2, 3, 4
    lrt_records: list[dict[str, float]] = []
    for m_cand in range(1, 5):
        model_m = FactorAnalysisEM(n_factors=m_cand, max_iter=1000, tol=1e-10, init="pc").fit(X)
        lrt = likelihood_ratio_test(
            model_m.sample_cov_, model_m.loadings_, model_m.specific_variances_, n
        )
        lrt_records.append(
            {
                "m": m_cand,
                "df": lrt.degrees_of_freedom,
                "log_likelihood": model_m.log_likelihood_,
                "statistic": lrt.statistic,
                "p_value": lrt.p_value,
                "n_iter": model_m.n_iter_,
            }
        )

    # 5. Compute factor scores (Thomson vs Bartlett)
    scores_reg = em_pc.transform(X, method="regression", loadings=rot_em.loadings[:, perm])
    scores_wls = em_pc.transform(X, method="bartlett", loadings=rot_em.loadings[:, perm])
    score_corr = [
        float(np.corrcoef(scores_reg[:, j], scores_wls[:, j])[0, 1]) for j in range(m_true)
    ]

    # 6. Render publication-quality figures to docs/assets/
    plot_em_convergence(em_pc, em_rand, ASSETS_DIR / "em-convergence.png")
    plot_loadings_comparison(
        feature_names,
        factor_names,
        L_true_std,
        L_unrot_std,
        L_rot_std_aligned,
        congruences,
        ASSETS_DIR / "loadings-comparison.png",
    )
    plot_model_selection(
        pc_corr.eigenvalues_, lrt_records, ASSETS_DIR / "model-selection-diagnostics.png"
    )
    plot_em_vs_pc_validation(
        feature_names,
        res_em_corr,
        res_pc_corr,
        psi_true_std,
        psi_em_std,
        psi_pc_std,
        scale_factors,
        em_scale_corr_err,
        pc_scale_corr_err,
        ASSETS_DIR / "em-vs-pc-validation.png",
    )

    # 7. Print summary table for reproducibility and reporting
    print("=" * 72)
    print(f"Factor Analysis Empirical Summary (n={n}, p={p}, m_true={m_true})")
    print("=" * 72)
    print(f"KMO overall sampling adequacy : {kmo.overall:.4f}")
    print(
        f"Bartlett sphericity test      : chi2={bartlett.statistic:.2f}, "
        f"df={bartlett.degrees_of_freedom}, p={bartlett.p_value:.3e}"
    )
    print(
        f"EM (PC init)                  : converged={em_pc.converged_}, "
        f"iter={em_pc.n_iter_}, ll={em_pc.log_likelihood_:.4f}"
    )
    print(
        f"EM (Random init)              : converged={em_rand.converged_}, "
        f"iter={em_rand.n_iter_}, ll={em_rand.log_likelihood_:.4f}"
    )
    print(f"PC FA (covariance)            : ll={pc_fa.log_likelihood_:.4f}")
    print(f"||S_n - Sigma_hat||_F         : EM={frob_em_vs_s:.4f} vs PC={frob_pc_vs_s:.4f}")
    print(f"||R_n - R_hat||_F (corr)      : EM={frob_em_corr:.4f} vs PC={frob_pc_corr:.4f}")
    print(f"||Sigma_true - Sigma_hat||_F  : EM={frob_em_vs_true:.4f} vs PC={frob_pc_vs_true:.4f}")
    print(
        f"Uniqueness MAE / Bias (std)   : EM={psi_mae_em:.4f} ({psi_bias_em:+.4f}) "
        f"vs PC={psi_mae_pc:.4f} ({psi_bias_pc:+.4f})"
    )
    print(
        f"Goodness-of-fit LRT (m=3)     : EM T={lrt_em_3.statistic:.2f} (p={lrt_em_3.p_value:.4f}) "
        f"vs PC T={lrt_pc_3.statistic:.2f} (p={lrt_pc_3.p_value:.3e})"
    )
    print(
        f"Tucker congruence (Varimax)   : EM={np.mean(congruences):.4f} "
        f"vs PC={np.mean(pc_congruences):.4f}"
    )
    print("Scale-invariance stress test (||R_n - R_hat||_F across unit multipliers):")
    for s, e_em, e_pc in zip(scale_factors, em_scale_corr_err, pc_scale_corr_err, strict=True):
        print(f"  s={s:4.1f}x -> EM={e_em:.4f} | PC={e_pc:.4f}")
    print(f"Thomson-Bartlett score corr   : {np.round(score_corr, 4)}")
    print("\nLikelihood Ratio Test across candidate m:")
    print(pd.DataFrame(lrt_records).to_string(index=False))
    print("\nStandardized Varimax-Rotated Loadings (Aligned):")
    rot_df = pd.DataFrame(
        L_rot_std_aligned,
        index=feature_names,
        columns=factor_names,
    )
    rot_df["communality_std"] = np.sum(L_rot_std_aligned**2, axis=1)
    rot_df["uniqueness_std"] = em_pc.specific_variances_ / np.diag(em_pc.sample_cov_)
    print(rot_df.round(3).to_string())
    print("\nSaved figures to:", ASSETS_DIR)


if __name__ == "__main__":
    main()
