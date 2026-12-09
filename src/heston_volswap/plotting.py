"""Publication-quality figure generation for the Heston volatility swap convexity study."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

# Colorblind-safe palette
C_MC = "#1D3557"
C_MC_FILL = "#A8DADC"
C_1ST = "#6C757D"
C_2ND = "#0077B6"
C_3RD = "#D95F02"
C_ALERT = "#C1121F"
C_TEAL = "#2A9D8F"

STYLE_RC = {
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CBD5E0",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E0")
    ax.set_axisbelow(True)


def _format_maturity_labels(maturities: np.ndarray) -> list[str]:
    labels = []
    for t in maturities:
        months = round(t * 12)
        if abs(t - months / 12.0) < 0.02 and months < 12:
            labels.append(f"{months}M")
        elif abs(t - round(t)) < 0.02:
            labels.append(f"{int(round(t))}Y")
        else:
            labels.append(f"{t:.2f}Y")
    return labels


def plot_approx_vs_mc(df_sigma: pd.DataFrame, df_maturity: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Approximation vs. Monte Carlo volatility swap strikes across sigma and T."""
    with plt.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

        for ax, df, x_col, xlabel, title in [
            (ax1, df_sigma, "sigma", r"Vol-of-vol $\sigma$", r"(a) Strike vs. $\sigma$ ($T = 3\mathrm{M},\ \kappa = 3$)"),
            (ax2, df_maturity, "maturity", r"Maturity $T$ (years)", r"(b) Strike vs. Maturity $T$ ($\sigma = 0.5,\ \kappa = 3$)"),
        ]:
            x = df[x_col].to_numpy()
            mc = df["mc_vol_strike"].to_numpy() * 100.0
            ci = 1.96 * df["mc_vol_se"].to_numpy() * 100.0

            ax.fill_between(x, mc - ci, mc + ci, color=C_MC_FILL, alpha=0.55, label="MC 95% CI")
            ax.plot(x, mc, "o-", color=C_MC, linewidth=2.2, markersize=6, label=r"Exact MC ($\mathbb{E}[\sqrt{RV_d}]$)")
            ax.plot(x, df["k_vol_1st"].to_numpy() * 100.0, "--", color=C_1ST, linewidth=1.8, marker="d", markersize=5, label=r"1st order ($\sqrt{K_d}$)")
            ax.plot(x, df["k_vol_2nd"].to_numpy() * 100.0, "s-", color=C_2ND, linewidth=1.9, markersize=5.5, label="2nd order Taylor")
            ax.plot(x, df["k_vol_3rd"].to_numpy() * 100.0, "^-", color=C_3RD, linewidth=1.9, markersize=6, label="3rd order Taylor")

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Volatility swap strike (%)")
            ax.set_title(title, pad=10)
            _style_ax(ax)

        ax2.set_xticks(df_maturity["maturity"].to_numpy())
        ax2.set_xticklabels(_format_maturity_labels(df_maturity["maturity"].to_numpy()))

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03))
        fig.suptitle("Volatility Swap Strike: Exact Monte Carlo vs. Taylor Approximations", fontsize=13.5, fontweight="bold", y=1.10)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)


def plot_error_vs_sigma(df_sigma: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Signed bps error and relative error vs. volatility of volatility sigma."""
    with plt.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 7.2), sharex=True)

        x = df_sigma["sigma"].to_numpy()
        feller_sigma = math.sqrt(2.0 * float(df_sigma["kappa"].iloc[0]) * float(df_sigma["theta"].iloc[0]))

        # Top: Signed error in volatility bps (1 vol point = 100 bps)
        ax1.axhline(0.0, color="#2D3748", linewidth=1.0, linestyle="-")
        ax1.errorbar(
            x,
            df_sigma["err_1st_signed"].to_numpy() * 1e4,
            yerr=1.96 * df_sigma["paired_se_1st"].to_numpy() * 1e4,
            fmt="d--", color=C_1ST, capsize=3, linewidth=1.7, label=r"1st order ($\sqrt{K_d} - K_{\mathrm{vol}}$)",
        )
        ax1.errorbar(
            x,
            df_sigma["err_2nd_signed"].to_numpy() * 1e4,
            yerr=1.96 * df_sigma["paired_se_2nd"].to_numpy() * 1e4,
            fmt="s-", color=C_2ND, capsize=3, linewidth=2.0, label="2nd order Taylor",
        )
        ax1.errorbar(
            x,
            df_sigma["err_3rd_signed"].to_numpy() * 1e4,
            yerr=1.96 * df_sigma["paired_se_3rd"].to_numpy() * 1e4,
            fmt="^-", color=C_3RD, capsize=3, linewidth=2.0, label="3rd order Taylor",
        )
        ax1.axvline(feller_sigma, color=C_ALERT, linestyle=":", linewidth=1.4, label=rf"Feller limit ($\sigma_F = {feller_sigma:.2f}$)")
        ax1.set_ylabel("Signed pricing error (bps)")
        ax1.set_title(r"Pricing Error vs. Vol-of-Vol $\sigma$ ($\kappa=3,\ \theta=0.04,\ \rho=-0.7,\ T=0.25$)", pad=10)
        _style_ax(ax1)
        ax1.legend(loc="upper left", ncol=2)

        # Bottom: Relative error (%) + Relative Std Dev of RV_d
        ax2.plot(x, df_sigma["err_1st_rel"].to_numpy() * 100.0, "d--", color=C_1ST, linewidth=1.7, label="1st order error (%)")
        ax2.plot(x, df_sigma["err_2nd_rel"].to_numpy() * 100.0, "s-", color=C_2ND, linewidth=2.0, label="2nd order error (%)")
        ax2.plot(x, df_sigma["err_3rd_rel"].to_numpy() * 100.0, "^-", color=C_3RD, linewidth=2.0, label="3rd order error (%)")
        ax2.axvline(feller_sigma, color=C_ALERT, linestyle=":", linewidth=1.4)
        ax2.set_xlabel(r"Volatility of volatility $\sigma$")
        ax2.set_ylabel("Absolute relative error (%)")
        _style_ax(ax2)

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.plot(x, df_sigma["rv_rel_std"].to_numpy(), "o:", color=C_TEAL, linewidth=1.6, markersize=5, label=r"$\mathrm{RSD}(RV_d)$ (right)")
        ax2_r.axhline(0.30, color=C_TEAL, linestyle="--", linewidth=1.1, alpha=0.8, label=r"$\mathrm{RSD}=0.30$ threshold")
        ax2_r.set_ylabel(r"Relative std dev $\mathrm{Std}(RV_d)/K_d$", color=C_TEAL)
        ax2_r.tick_params(axis="y", labelcolor=C_TEAL)

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2)

        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)


def plot_error_vs_maturity(df_maturity: pd.DataFrame, out_path: Path) -> None:
    """Figure 3: Pricing error and RV_d skewness/dispersion across maturities."""
    with plt.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

        x = df_maturity["maturity"].to_numpy()
        labels = _format_maturity_labels(x)
        idx = np.arange(len(x))

        # Left: Relative error (%)
        ax1.plot(idx, df_maturity["err_1st_rel"].to_numpy() * 100.0, "d--", color=C_1ST, linewidth=1.8, markersize=6, label="1st order (uncorrected)")
        ax1.plot(idx, df_maturity["err_2nd_rel"].to_numpy() * 100.0, "s-", color=C_2ND, linewidth=2.0, markersize=6, label="2nd order Taylor")
        ax1.plot(idx, df_maturity["err_3rd_rel"].to_numpy() * 100.0, "^-", color=C_3RD, linewidth=2.0, markersize=6.5, label="3rd order Taylor")
        ax1.set_xticks(idx)
        ax1.set_xticklabels(labels)
        ax1.set_xlabel("Maturity $T$")
        ax1.set_ylabel("Absolute relative error (%)")
        ax1.set_title("(a) Relative Pricing Error vs. Maturity", pad=10)
        _style_ax(ax1)
        ax1.set_ylim(0.0, ax1.get_ylim()[1] * 1.24)
        ax1.legend(loc="upper left")

        # Right: Signed error (bps) + skewness context
        ax2.axhline(0.0, color="#2D3748", linewidth=1.0)
        ax2.plot(idx, df_maturity["err_2nd_signed"].to_numpy() * 1e4, "s-", color=C_2ND, linewidth=2.0, markersize=6, label="2nd order signed error (bps)")
        ax2.plot(idx, df_maturity["err_3rd_signed"].to_numpy() * 1e4, "^-", color=C_3RD, linewidth=2.0, markersize=6.5, label="3rd order signed error (bps)")
        ax2.set_xticks(idx)
        ax2.set_xticklabels(labels)
        ax2.set_xlabel("Maturity $T$")
        ax2.set_ylabel("Signed error vs. MC (bps)")
        ax2.set_title(r"(b) Signed Error & $RV_d$ Distribution Moments", pad=10)
        _style_ax(ax2)
        y2_min, y2_max = ax2.get_ylim()
        ax2.set_ylim(y2_min, y2_max + 0.30 * (y2_max - y2_min))

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.plot(idx, df_maturity["rv_rel_std"].to_numpy(), "o:", color=C_TEAL, linewidth=1.6, label=r"$\mathrm{RSD}(RV_d)$ (right)")
        ax2_r.plot(idx, df_maturity["rv_skewness"].to_numpy(), "P--", color="#7B2CBF", linewidth=1.5, alpha=0.85, label=r"Skewness$(RV_d)$ (right)")
        y2r_min, y2r_max = ax2_r.get_ylim()
        ax2_r.set_ylim(y2r_min, y2r_max + 0.30 * (y2r_max - y2r_min))
        ax2_r.set_ylabel("Dimensionless moment", color="#4A5568")

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)

        fig.suptitle(r"Maturity Dependence of Convexity Corrections ($\kappa=3,\ \sigma=0.5,\ \rho=-0.7$)", fontsize=13.5, fontweight="bold", y=1.03)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)


def plot_sampling_frequency(df_sampling: pd.DataFrame, out_path: Path) -> None:
    """Figure 4: Daily vs. Weekly vs. Monthly sampling comparison at T = 1 year."""
    with plt.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

        names = [s.replace("exp5_sampling_", "").capitalize() for s in df_sampling["experiment"]]
        n_obs = df_sampling["n_obs"].to_numpy()
        x_labels = [f"{name}\n($N={n}$)" for name, n in zip(names, n_obs)]
        x = np.arange(len(names))
        w = 0.19

        # Left: Strikes (%)
        ax1.bar(x - 1.5 * w, df_sampling["mc_vol_strike"].to_numpy() * 100.0, width=w, color=C_MC, label="Exact MC")
        ax1.bar(x - 0.5 * w, df_sampling["k_vol_1st"].to_numpy() * 100.0, width=w, color=C_1ST, label=r"1st order ($\sqrt{K_d}$)")
        ax1.bar(x + 0.5 * w, df_sampling["k_vol_2nd"].to_numpy() * 100.0, width=w, color=C_2ND, label="2nd order")
        ax1.bar(x + 1.5 * w, df_sampling["k_vol_3rd"].to_numpy() * 100.0, width=w, color=C_3RD, label="3rd order")

        ymin = min(df_sampling["mc_vol_strike"].min(), df_sampling["k_vol_2nd"].min()) * 100.0 - 1.5
        ymax = max(df_sampling["k_vol_1st"].max(), df_sampling["k_vol_3rd"].max()) * 100.0 + 1.2
        ax1.set_ylim(max(0.0, ymin), ymax)
        ax1.set_xticks(x)
        ax1.set_xticklabels(x_labels)
        ax1.set_ylabel("Volatility swap strike (%)")
        ax1.set_title("(a) Volatility Swap Strike by Sampling Frequency", pad=10)
        _style_ax(ax1)
        ax1.legend(loc="upper left", ncol=2)

        # Right: Relative pricing error (%) + MC convexity adjustment
        ax2.bar(x - w, df_sampling["err_1st_rel"].to_numpy() * 100.0, width=w, color=C_1ST, label="1st order error (%)")
        ax2.bar(x, df_sampling["err_2nd_rel"].to_numpy() * 100.0, width=w, color=C_2ND, label="2nd order error (%)")
        ax2.bar(x + w, df_sampling["err_3rd_rel"].to_numpy() * 100.0, width=w, color=C_3RD, label="3rd order error (%)")

        for i in range(len(x)):
            e1 = df_sampling["err_1st_rel"].iloc[i] * 100.0
            e2 = df_sampling["err_2nd_rel"].iloc[i] * 100.0
            e3 = df_sampling["err_3rd_rel"].iloc[i] * 100.0
            ax2.text(x[i] - w, e1 + 0.15, f"{e1:.2f}%", ha="center", va="bottom", fontsize=8)
            ax2.text(x[i], e2 + 0.15, f"{e2:.2f}%", ha="center", va="bottom", fontsize=8)
            ax2.text(x[i] + w, e3 + 0.15, f"{e3:.2f}%", ha="center", va="bottom", fontsize=8)

        ax2.set_xticks(x)
        ax2.set_xticklabels(x_labels)
        ax2.set_ylabel("Absolute relative pricing error (%)")
        ax2.set_title("(b) Relative Approximation Error by Sampling Frequency", pad=10)
        _style_ax(ax2)
        ax2.legend(loc="upper left")

        fig.suptitle(r"Discrete Sampling Effect at $T = 1$ Year ($\kappa=3,\ \sigma=0.5,\ \rho=-0.7$)", fontsize=13.5, fontweight="bold", y=1.03)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)


def plot_2nd_vs_3rd_correction(df_kappa: pd.DataFrame, df_rho: pd.DataFrame, out_path: Path) -> None:
    """Figure 5: 2nd-order vs. 3rd-order correction across kappa and rho."""
    with plt.rc_context(STYLE_RC):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

        # Top-left: Error vs kappa
        ax = axes[0, 0]
        xk = df_kappa["kappa"].to_numpy()
        ax.plot(xk, df_kappa["err_1st_rel"].to_numpy() * 100.0, "d--", color=C_1ST, linewidth=1.7, label="1st order")
        ax.plot(xk, df_kappa["err_2nd_rel"].to_numpy() * 100.0, "s-", color=C_2ND, linewidth=2.0, label="2nd order")
        ax.plot(xk, df_kappa["err_3rd_rel"].to_numpy() * 100.0, "^-", color=C_3RD, linewidth=2.0, label="3rd order")
        ax.set_xlabel(r"Mean reversion $\kappa$")
        ax.set_ylabel("Relative pricing error (%)")
        ax.set_title(r"(a) Relative Error vs. $\kappa$", pad=8)
        _style_ax(ax)
        ax.legend(loc="upper right")

        # Top-right: Error vs rho
        ax = axes[0, 1]
        xr = df_rho["rho"].to_numpy()
        ax.plot(xr, df_rho["err_1st_rel"].to_numpy() * 100.0, "d--", color=C_1ST, linewidth=1.7, label="1st order")
        ax.plot(xr, df_rho["err_2nd_rel"].to_numpy() * 100.0, "s-", color=C_2ND, linewidth=2.0, label="2nd order")
        ax.plot(xr, df_rho["err_3rd_rel"].to_numpy() * 100.0, "^-", color=C_3RD, linewidth=2.0, label="3rd order")
        ax.set_xlabel(r"Correlation $\rho$")
        ax.set_ylabel("Relative pricing error (%)")
        ax.set_title(r"(b) Relative Error vs. $\rho$", pad=8)
        _style_ax(ax)
        yb_min, yb_max = ax.get_ylim()
        ax.set_ylim(yb_min, yb_max + 0.25 * (yb_max - yb_min))
        ax.legend(loc="upper right")

        # Bottom-left: Convexity adjustment magnitude (bps) vs kappa
        ax = axes[1, 0]
        ax.plot(xk, df_kappa["convexity_adj_mc"].to_numpy() * 1e4, "o-", color=C_MC, linewidth=2.1, label="MC exact adjustment")
        ax.plot(xk, df_kappa["convexity_adj_2nd"].to_numpy() * 1e4, "s-", color=C_2ND, linewidth=1.9, label="2nd order adjustment")
        ax.plot(xk, df_kappa["convexity_adj_3rd"].to_numpy() * 1e4, "^-", color=C_3RD, linewidth=1.9, label="3rd order adjustment")
        ax.set_xlabel(r"Mean reversion $\kappa$")
        ax.set_ylabel("Convexity adjustment (bps)")
        ax.set_title(r"(c) Convexity Adjustment Size vs. $\kappa$", pad=8)
        _style_ax(ax)
        ax.legend(loc="upper right")

        # Bottom-right: Skewness & 3rd/2nd ratio vs rho
        ax = axes[1, 1]
        ax.plot(xr, df_rho["convexity_adj_mc"].to_numpy() * 1e4, "o-", color=C_MC, linewidth=2.1, label="MC exact adjustment (bps)")
        ax.plot(xr, df_rho["convexity_adj_2nd"].to_numpy() * 1e4, "s-", color=C_2ND, linewidth=1.9, label="2nd order adjustment (bps)")
        ax.plot(xr, df_rho["convexity_adj_3rd"].to_numpy() * 1e4, "^-", color=C_3RD, linewidth=1.9, label="3rd order adjustment (bps)")
        ax.set_xlabel(r"Correlation $\rho$")
        ax.set_ylabel("Convexity adjustment (bps)")
        ax.set_title(r"(d) Convexity Adjustment Size vs. $\rho$", pad=8)
        _style_ax(ax)
        yd_min, yd_max = ax.get_ylim()
        ax.set_ylim(yd_min, yd_max + 0.25 * (yd_max - yd_min))
        ax.legend(loc="upper right")

        fig.suptitle(r"Second-Order vs. Third-Order Convexity Correction Across $\kappa$ and $\rho$", fontsize=13.5, fontweight="bold", y=1.01)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)


def plot_2d_accuracy_heatmaps(df_grid: pd.DataFrame, out_error_path: Path, out_validity_path: Path) -> None:
    """Figure 6a & 6b: 2D (sigma x T) accuracy heatmaps and empirical validity map across kappa."""
    kappas = sorted(df_grid["kappa"].unique())
    sigmas = sorted(df_grid["sigma"].unique())
    maturities = sorted(df_grid["maturity"].unique())
    mat_labels = _format_maturity_labels(np.array(maturities))

    with plt.rc_context(STYLE_RC):
        # --- 6a: Error heatmaps (2 rows: 2nd order, 3rd order; cols: kappa) ---
        fig, axes = plt.subplots(2, len(kappas), figsize=(4.4 * len(kappas) + 1.0, 7.8), sharex=True, sharey=True)
        if len(kappas) == 1:
            axes = axes[:, np.newaxis]

        vmax = min(25.0, float(max(df_grid["err_2nd_rel"].max(), df_grid["err_3rd_rel"].max()) * 100.0))
        vmax = max(vmax, 5.0)
        cmap = plt.get_cmap("YlOrRd")

        im_last = None
        for col_idx, kappa in enumerate(kappas):
            sub = df_grid[df_grid["kappa"] == kappa]
            piv2 = sub.pivot(index="sigma", columns="maturity", values="err_2nd_rel").loc[sigmas, maturities] * 100.0
            piv3 = sub.pivot(index="sigma", columns="maturity", values="err_3rd_rel").loc[sigmas, maturities] * 100.0

            for row_idx, (piv, row_title) in enumerate([(piv2, "2nd-Order Rel. Error (%)"), (piv3, "3rd-Order Rel. Error (%)")]):
                ax = axes[row_idx, col_idx]
                arr = piv.to_numpy()
                im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax)
                im_last = im

                for i in range(arr.shape[0]):
                    for j in range(arr.shape[1]):
                        val = arr[i, j]
                        txt_color = "white" if val > 0.55 * vmax else "#1A202C"
                        ax.text(j, i, f"{val:.2f}%", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight="bold")

                if row_idx == 0:
                    ax.set_title(rf"$\kappa = {kappa:g}$", pad=8)
                if col_idx == 0:
                    ax.set_ylabel(f"{row_title}\n" + r"$\sigma$")
                ax.set_xticks(np.arange(len(maturities)))
                ax.set_xticklabels(mat_labels)
                ax.set_yticks(np.arange(len(sigmas)))
                ax.set_yticklabels([f"{s:g}" for s in sigmas])
                if row_idx == 1:
                    ax.set_xlabel("Maturity $T$")

        fig.subplots_adjust(right=0.90, top=0.89, hspace=0.18, wspace=0.12)
        cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.72])
        cbar = fig.colorbar(im_last, cax=cbar_ax)
        cbar.set_label("Absolute relative pricing error (%)")
        fig.suptitle(r"2D Accuracy Heatmaps Across $(\sigma, T)$ and Mean Reversion $\kappa$", fontsize=13.5, fontweight="bold", y=0.97)
        out_error_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_error_path)
        plt.close(fig)

        # --- 6b: Practical Regime / Validity Boundary Map ---
        # Categories:
        # 0: Best = 2nd order and error < 1% ("2nd-Order Accurate (<1%)")
        # 1: Best = 3rd order and error < 1% ("3rd-Order Needed (<1%)")
        # 2: Moderate error 1% - 3% ("Moderate Error (1-3%)")
        # 3: Breakdown > 3% ("Unreliable (>3%, Use MC)")
        fig2, axes2 = plt.subplots(1, len(kappas), figsize=(4.5 * len(kappas) + 0.5, 4.6), sharey=True)
        if len(kappas) == 1:
            axes2 = [axes2]

        regime_cmap = ListedColormap(["#2A9D8F", "#3A86FF", "#F4A261", "#D62828"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], regime_cmap.N)

        for col_idx, kappa in enumerate(kappas):
            ax = axes2[col_idx]
            sub = df_grid[df_grid["kappa"] == kappa]
            mat_code = np.zeros((len(sigmas), len(maturities)), dtype=int)
            mat_rsd = sub.pivot(index="sigma", columns="maturity", values="rv_rel_std").loc[sigmas, maturities].to_numpy()
            mat_e2 = sub.pivot(index="sigma", columns="maturity", values="err_2nd_rel").loc[sigmas, maturities].to_numpy() * 100.0
            mat_e3 = sub.pivot(index="sigma", columns="maturity", values="err_3rd_rel").loc[sigmas, maturities].to_numpy() * 100.0

            for i in range(len(sigmas)):
                for j in range(len(maturities)):
                    e2, e3 = mat_e2[i, j], mat_e3[i, j]
                    best_e = min(e2, e3)
                    if e2 < 1.0:
                        mat_code[i, j] = 0
                    elif e3 < 1.0:
                        mat_code[i, j] = 1
                    elif best_e < 3.0:
                        mat_code[i, j] = 2
                    else:
                        mat_code[i, j] = 3

            ax.imshow(mat_code, origin="lower", aspect="auto", cmap=regime_cmap, norm=norm)
            for i in range(len(sigmas)):
                for j in range(len(maturities)):
                    e2, e3 = mat_e2[i, j], mat_e3[i, j]
                    if e2 < 1.0:
                        disp_e, tag = e2, "2nd"
                    elif e3 < 1.0 or e3 < e2:
                        disp_e, tag = e3, "3rd"
                    else:
                        disp_e, tag = e2, "2nd"
                    txt_color = "white" if mat_code[i, j] in (0, 1, 3) else "#1A202C"
                    ax.text(
                        j, i,
                        f"{tag}: {disp_e:.1f}%\nRSD={mat_rsd[i, j]:.2f}",
                        ha="center", va="center", color=txt_color, fontsize=7.6, fontweight="bold",
                    )

            ax.set_title(rf"$\kappa = {kappa:g}$", pad=8)
            ax.set_xticks(np.arange(len(maturities)))
            ax.set_xticklabels(mat_labels)
            ax.set_yticks(np.arange(len(sigmas)))
            ax.set_yticklabels([f"{s:g}" for s in sigmas])
            ax.set_xlabel("Maturity $T$")
            if col_idx == 0:
                ax.set_ylabel(r"Vol-of-vol $\sigma$")

        legend_items = [
            Patch(facecolor="#2A9D8F", label="2nd-Order Sufficient (<1% err)"),
            Patch(facecolor="#3A86FF", label="3rd-Order Rescues (<1% err)"),
            Patch(facecolor="#F4A261", label="Moderate Error (1–3%)"),
            Patch(facecolor="#D62828", label="Breakdown (>3%, Use MC)"),
        ]
        fig2.legend(handles=legend_items, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05))
        fig2.suptitle(r"Empirical Validity Map Across $(\sigma, T, \kappa)$", fontsize=13.5, fontweight="bold", y=1.13)
        fig2.tight_layout()
        out_validity_path.parent.mkdir(parents=True, exist_ok=True)
        fig2.savefig(out_validity_path)
        plt.close(fig2)


def plot_convergence_and_timestep(
    df_conv: pd.DataFrame,
    df_timestep: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 7: MC path-count convergence (95% CI) and Euler time-step sensitivity."""
    with plt.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

        # Left: Convergence vs N_paths
        m = df_conv["n_paths"].to_numpy()
        k_mc = df_conv["mc_vol_strike"].to_numpy() * 100.0
        ci = 1.96 * df_conv["mc_vol_se"].to_numpy() * 100.0
        ref = k_mc[-1]

        ax1.fill_between(m, k_mc - ci, k_mc + ci, color=C_MC_FILL, alpha=0.6, label="95% Confidence Band")
        ax1.plot(m, k_mc, "o-", color=C_MC, linewidth=2.0, markersize=5.5, label=r"MC $\mathbb{E}[\sqrt{RV_d}]$")
        ax1.axhline(ref, color=C_ALERT, linestyle="--", linewidth=1.2, label=f"300k-path ref ({ref:.3f}%)")
        ax1.set_xscale("log")
        ax1.set_xlabel("Number of Monte Carlo paths (log scale)")
        ax1.set_ylabel("Volatility swap strike (%)")
        ax1.set_title(r"(a) Monte Carlo Convergence & 95% CI ($\sigma = 0.5$)", pad=10)
        _style_ax(ax1)
        ax1.legend(loc="upper right")

        # Right: Time-step sensitivity across substeps for sigma=0.5 and sigma=1.5
        for sigma, color, marker, label in [
            (0.5, C_2ND, "s-", r"Base ($\sigma=0.5$, Feller ratio $0.96$)"),
            (1.5, C_3RD, "^-", r"High vol-of-vol ($\sigma=1.5$, Feller ratio $0.11$)"),
        ]:
            sub = df_timestep[df_timestep["sigma"] == sigma].sort_values("dt", ascending=False)
            inv_dt = np.round(1.0 / sub["dt"].to_numpy()).astype(int)
            val = sub["mc_vol_strike"].to_numpy() * 100.0
            err = 1.96 * sub["mc_vol_se"].to_numpy() * 100.0
            # Show shift relative to finest step (dt -> smallest) in bps
            shift_bps = (sub["mc_vol_strike"].to_numpy() - sub["mc_vol_strike"].iloc[-1]) * 1e4
            err_bps = 1.96 * sub["mc_vol_se"].to_numpy() * 1e4
            x_idx = np.arange(len(inv_dt))
            ax2.errorbar(x_idx, shift_bps, yerr=err_bps, fmt=marker, color=color, capsize=3.5, linewidth=2.0, markersize=6, label=label)

        sub0 = df_timestep[df_timestep["sigma"] == 0.5].sort_values("dt", ascending=False)
        inv_dt_labels = [f"1/{int(round(1.0 / d))}" for d in sub0["dt"].to_numpy()]
        ax2.axhline(0.0, color="#2D3748", linewidth=1.0, linestyle=":")
        ax2.set_xticks(np.arange(len(inv_dt_labels)))
        ax2.set_xticklabels(inv_dt_labels)
        ax2.set_xlabel(r"Euler time step $\Delta t$ (years)")
        ax2.set_ylabel(r"Bias relative to finest $\Delta t$ (bps)")
        ax2.set_title(r"(b) Euler Time-Step Sensitivity ($T = 0.25$, 100k paths)", pad=10)
        _style_ax(ax2)
        ax2.legend(loc="best")

        fig.suptitle("Monte Carlo Benchmark Stability: Path Convergence & Time-Step Sensitivity", fontsize=13.5, fontweight="bold", y=1.03)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
