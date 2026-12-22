"""End-to-end Factor Analysis pipeline, empirical validation, and figure generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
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


def plot_generative_model_diagram(output_path: Path) -> None:
    """Render a publication-grade schematic of the Orthogonal Factor Model and EM loop."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Graphical Model
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("(a) Orthogonal Factor Generative Model", pad=8)

    # Plate box for k = 1..n
    plate = mpatches.FancyBboxPatch(
        (0.4, 0.4),
        9.1,
        6.1,
        boxstyle="round,pad=0.15,rounding_size=0.25",
        linewidth=1.2,
        edgecolor="#475569",
        facecolor="#F8FAFC",
        linestyle="--",
    )
    ax.add_patch(plate)
    ax.text(9.2, 0.65, r"$k = 1, \dots, n$", ha="right", va="bottom", fontsize=9.5, color="#334155")

    # Latent factor nodes f_1, ..., f_m
    f_xs = [2.2, 5.0, 7.8]
    f_labels = [r"$F_1$", r"$F_2$", r"$F_m$"]
    for x, label in zip(f_xs, f_labels, strict=True):
        circ = mpatches.Circle((x, 5.35), 0.58, facecolor="#DBEAFE", edgecolor="#1D4ED8", lw=1.6)
        ax.add_patch(circ)
        ax.text(
            x,
            5.35,
            label,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#1E3A8A",
        )
    ax.text(6.4, 5.35, r"$\cdots$", ha="center", va="center", fontsize=13, color="#1E3A8A")
    ax.text(
        5.0,
        6.22,
        r"Latent common factors  $\mathbf{f}_k \sim \mathcal{N}_m(\mathbf{0}, \mathbf{I}_m)$",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#1E3A8A",
    )

    # Observed variable nodes x_1, ..., x_p
    x_xs = [1.8, 3.9, 6.1, 8.2]
    x_labels = [r"$X_1$", r"$X_2$", r"$X_3$", r"$X_p$"]
    for x, label in zip(x_xs, x_labels, strict=True):
        rect = mpatches.FancyBboxPatch(
            (x - 0.52, 2.55),
            1.04,
            0.85,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            facecolor="#E2E8F0",
            edgecolor="#0F172A",
            lw=1.5,
        )
        ax.add_patch(rect)
        ax.text(
            x,
            2.97,
            label,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.text(7.15, 2.97, r"$\cdots$", ha="center", va="center", fontsize=13, color="#0F172A")

    # Arrows from F to X (loading matrix L)
    for fx in f_xs:
        for xx in x_xs:
            ax.annotate(
                "",
                xy=(xx, 3.45),
                xytext=(fx, 4.75),
                arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 1.0, "alpha": 0.72},
            )
    ax.text(
        5.0,
        4.12,
        r"Loadings $\mathbf{L} \in \mathbb{R}^{p \times m}$",
        ha="center",
        va="center",
        fontsize=9.2,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "alpha": 0.95,
        },
    )

    # Specific error nodes eps_1, ..., eps_p
    e_labels = [r"$\varepsilon_1$", r"$\varepsilon_2$", r"$\varepsilon_3$", r"$\varepsilon_p$"]
    for xx, elab in zip(x_xs, e_labels, strict=True):
        circ = mpatches.Circle((xx, 1.48), 0.40, facecolor="#FEF3C7", edgecolor="#B45309", lw=1.4)
        ax.add_patch(circ)
        ax.text(xx, 1.48, elab, ha="center", va="center", fontsize=10, color="#78350F")
        ax.annotate(
            "",
            xy=(xx, 2.52),
            xytext=(xx, 1.90),
            arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 1.25},
        )
    ax.text(
        4.4,
        0.58,
        r"Unique errors $\varepsilon_k \sim \mathcal{N}_p(\mathbf{0}, \Psi)$, "
        r"$\Psi = \mathrm{diag}(\psi_1,\dots,\psi_p)$",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#78350F",
    )

    # Panel B: EM Algorithm Cycle
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 7.2)
    ax2.axis("off")
    ax2.set_title("(b) Expectation-Maximization Estimation Loop", pad=8)

    boxes = [
        (
            5.0,
            5.85,
            8.2,
            1.15,
            "#F1F5F9",
            "#334155",
            "1. Initialize Parameters",
            r"Compute $\mathbf{S}_n = \frac{1}{n}\sum_k \tilde{\mathbf{x}}_k "
            r"\tilde{\mathbf{x}}_k^\top$; set $(\mathbf{L}^{(0)}, \Psi^{(0)})$",
        ),
        (
            5.0,
            3.95,
            8.2,
            1.45,
            "#DBEAFE",
            "#1D4ED8",
            "2. E-Step (Posterior Moments via Woodbury)",
            r"$\mathbf{V}^{(t)} = (\mathbf{I}_m + \mathbf{L}^{(t)\top}(\Psi^{(t)})^{-1}"
            r"\mathbf{L}^{(t)})^{-1}$,  $\beta^{(t)} = \mathbf{V}^{(t)}\mathbf{L}^{(t)\top}"
            r"(\Psi^{(t)})^{-1}$",
        ),
        (
            5.0,
            1.95,
            8.2,
            1.45,
            "#DCFCE7",
            "#15803D",
            "3. M-Step (Closed-Form Parameter Update)",
            r"$\mathbf{L}^{(t+1)} = \mathbf{C}_{xf}\mathbf{C}_{ff}^{-1}$,   "
            r"$\Psi^{(t+1)} = \mathrm{diag}(\mathbf{S}_n - "
            r"\mathbf{L}^{(t+1)}\mathbf{C}_{xf}^\top)$",
        ),
    ]
    for cx, cy, w, h, fc, ec, title, body in boxes:
        patch = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.1,rounding_size=0.22",
            facecolor=fc,
            edgecolor=ec,
            lw=1.5,
        )
        ax2.add_patch(patch)
        ax2.text(
            cx,
            cy + h * 0.19,
            title,
            ha="center",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color=ec,
        )
        ax2.text(cx, cy - h * 0.21, body, ha="center", va="center", fontsize=8.5, color="#0F172A")

    # Downward arrows
    ax2.annotate(
        "",
        xy=(5.0, 4.74),
        xytext=(5.0, 5.22),
        arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#334155"},
    )
    ax2.annotate(
        "",
        xy=(5.0, 2.74),
        xytext=(5.0, 3.18),
        arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#1D4ED8"},
    )

    # Feedback arrow from M-step back to E-step
    ax2.annotate(
        "",
        xy=(9.25, 3.95),
        xytext=(9.25, 1.95),
        arrowprops={
            "arrowstyle": "->",
            "lw": 1.6,
            "color": "#0F766E",
            "connectionstyle": "arc3,rad=-0.42",
        },
    )
    ax2.text(
        9.85,
        2.95,
        "Iterate until\n" + r"$\Delta \ell \leq \mathrm{tol}$",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#0F766E",
        rotation=90,
    )

    # Bottom convergence note
    ax2.text(
        5.0,
        0.55,
        r"Guaranteed monotonicity: $\ell(\mathbf{L}^{(t+1)}, \Psi^{(t+1)}) "
        r"\geq \ell(\mathbf{L}^{(t)}, \Psi^{(t)})$",
        ha="center",
        va="center",
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF9C3", "edgecolor": "#CA8A04"},
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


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

    # 3. Rotate EM loadings via Varimax & align to ground truth
    rot_em = em_pc.rotate(method="varimax", normalize=True)
    # Standardize loadings by sample std for interpretable correlation-scale comparison
    sample_std = np.sqrt(np.diag(em_pc.sample_cov_))
    true_std = np.sqrt(np.diag(L_true @ L_true.T + np.diag(psi_true)))
    L_true_std = L_true / true_std[:, None]
    L_unrot_std = em_pc.loadings_ / sample_std[:, None]
    L_rot_std_raw = rot_em.loadings / sample_std[:, None]
    L_rot_std_aligned, congruences, perm = tucker_congruence(L_rot_std_raw, L_true_std)

    # Covariance reconstruction error (Frobenius norm)
    sigma_true = L_true @ L_true.T + np.diag(psi_true)
    frob_em_vs_s = float(np.linalg.norm(em_pc.residual_covariance(), ord="fro"))
    frob_pc_vs_s = float(np.linalg.norm(pc_fa.residual_covariance(), ord="fro"))
    frob_em_vs_true = float(
        np.linalg.norm(em_pc.reconstructed_covariance() - sigma_true, ord="fro")
    )
    frob_pc_vs_true = float(
        np.linalg.norm(pc_fa.reconstructed_covariance() - sigma_true, ord="fro")
    )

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
    plot_generative_model_diagram(ASSETS_DIR / "orthogonal-factor-model.png")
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
    print(f"||Sigma_true - Sigma_hat||_F  : EM={frob_em_vs_true:.4f} vs PC={frob_pc_vs_true:.4f}")
    print(
        f"Tucker congruence (Varimax)   : {np.round(congruences, 4)} "
        f"(mean={np.mean(congruences):.4f})"
    )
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
