"""Research experiments (Experiments 1-6 from Section 7) and diagnostic plotting."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd

from .params import (
    MONTHS_PER_YEAR,
    TRADING_DAYS_PER_YEAR,
    WEEKS_PER_YEAR,
    ContractSpec,
    HestonParams,
    SimulationConfig,
    default_base_contract,
    default_base_params,
)
from .pricing import VolatilitySwapAnalysis, run_pricing_pipeline


def analysis_to_record(label: str, res: VolatilitySwapAnalysis) -> dict:
    """Flatten VolatilitySwapAnalysis into a tabular dict for DataFrame/CSV export."""
    return {
        "experiment": label,
        "kappa": res.params.kappa,
        "theta": res.params.theta,
        "sigma": res.params.sigma,
        "rho": res.params.rho,
        "v0": res.params.v0,
        "feller_ratio": res.params.feller_ratio,
        "feller_ok": res.params.is_feller_satisfied,
        "maturity": res.contract.maturity,
        "n_obs": res.contract.n_obs,
        "annualisation": res.contract.annualisation_factor,
        "n_paths": res.n_paths,
        "dt": res.dt,
        "k_var_cont": res.rv_moments.continuous_kvar,
        "k_d_analytic": res.rv_moments.analytic_kd,
        "k_d_mc": res.rv_moments.mc_mean,
        "k_d_mc_se": res.rv_moments.mc_mean_se,
        "rv_var": res.rv_moments.variance,
        "rv_rel_std": res.rv_moments.relative_std,
        "rv_skewness": res.rv_moments.skewness,
        "rv_excess_kurtosis": res.rv_moments.excess_kurtosis,
        "mc_vol_strike": res.mc_vol_strike,
        "mc_vol_se": res.mc_vol_se,
        "k_vol_1st": res.order_1.strike,
        "k_vol_2nd": res.order_2.strike,
        "k_vol_3rd": res.order_3.strike,
        "err_1st_signed": res.order_1.signed_error,
        "err_1st_abs": res.order_1.abs_error,
        "err_1st_rel": res.order_1.rel_error,
        "err_2nd_signed": res.order_2.signed_error,
        "err_2nd_abs": res.order_2.abs_error,
        "err_2nd_rel": res.order_2.rel_error,
        "err_3rd_signed": res.order_3.signed_error,
        "err_3rd_abs": res.order_3.abs_error,
        "err_3rd_rel": res.order_3.rel_error,
        "paired_se_1st": res.order_1.paired_diff_se,
        "paired_se_2nd": res.order_2.paired_diff_se,
        "paired_se_3rd": res.order_3.paired_diff_se,
        "convexity_adj_mc": res.convexity_adj_mc,
        "convexity_adj_2nd": res.convexity_adj_2nd,
        "convexity_adj_3rd": res.convexity_adj_3rd,
        "third_to_second_ratio": res.third_to_second_ratio,
        "validity_status": res.validity_status,
        "cir_max_rel_mean_err": res.cir_validation.max_rel_mean_err,
        "cir_max_rel_var_err": res.cir_validation.max_rel_var_err,
        "sim_runtime_s": res.sim_runtime_seconds,
    }


def run_experiment_1_vol_of_vol(
    sigmas: Iterable[float] = (0.1, 0.3, 0.5, 1.0, 1.5),
    sim_config: SimulationConfig | None = None,
) -> pd.DataFrame:
    """Experiment 1: Effect of volatility of volatility sigma."""
    base = default_base_params()
    contract = default_base_contract()
    cfg = sim_config or SimulationConfig()
    rows = []
    for idx, sigma in enumerate(sigmas):
        p = HestonParams(kappa=base.kappa, theta=base.theta, sigma=sigma, rho=base.rho, v0=base.v0)
        res = run_pricing_pipeline(p, contract, SimulationConfig(**{**asdict(cfg), "seed": cfg.seed + idx}))
        rows.append(analysis_to_record("exp1_sigma", res))
    return pd.DataFrame(rows)


def run_experiment_2_maturity(
    maturities: Iterable[float] = (1.0 / 12.0, 0.25, 1.0, 2.0),
    sim_config: SimulationConfig | None = None,
) -> pd.DataFrame:
    """Experiment 2: Effect of maturity T."""
    base = default_base_params()
    cfg = sim_config or SimulationConfig()
    rows = []
    for idx, t_mat in enumerate(maturities):
        contract = ContractSpec.from_annualisation(t_mat, TRADING_DAYS_PER_YEAR)
        res = run_pricing_pipeline(base, contract, SimulationConfig(**{**asdict(cfg), "seed": cfg.seed + idx}))
        rows.append(analysis_to_record("exp2_maturity", res))
    return pd.DataFrame(rows)


def run_experiment_3_mean_reversion(
    kappas: Iterable[float] = (0.5, 1.0, 3.0, 6.0),
    sim_config: SimulationConfig | None = None,
) -> pd.DataFrame:
    """Experiment 3: Effect of mean reversion speed kappa."""
    base = default_base_params()
    contract = default_base_contract()
    cfg = sim_config or SimulationConfig()
    rows = []
    for idx, kappa in enumerate(kappas):
        p = HestonParams(kappa=kappa, theta=base.theta, sigma=base.sigma, rho=base.rho, v0=base.v0)
        res = run_pricing_pipeline(p, contract, SimulationConfig(**{**asdict(cfg), "seed": cfg.seed + idx}))
        rows.append(analysis_to_record("exp3_kappa", res))
    return pd.DataFrame(rows)


def run_experiment_4_correlation(
    rhos: Iterable[float] = (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9),
    sim_config: SimulationConfig | None = None,
) -> pd.DataFrame:
    """Experiment 4: Effect of spot-variance correlation rho."""
    base = default_base_params()
    contract = default_base_contract()
    cfg = sim_config or SimulationConfig()
    rows = []
    for idx, rho in enumerate(rhos):
        p = HestonParams(kappa=base.kappa, theta=base.theta, sigma=base.sigma, rho=rho, v0=base.v0)
        res = run_pricing_pipeline(p, contract, SimulationConfig(**{**asdict(cfg), "seed": cfg.seed + idx}))
        rows.append(analysis_to_record("exp4_rho", res))
    return pd.DataFrame(rows)


def run_experiment_5_sampling_frequency(
    sim_config: SimulationConfig | None = None,
) -> pd.DataFrame:
    """Experiment 5: Sampling frequency (daily, weekly, monthly) at T = 1 year."""
    base = default_base_params()
    cfg = sim_config or SimulationConfig()
    freqs = [
        ("daily", TRADING_DAYS_PER_YEAR, max(1, cfg.substeps_per_obs)),
        ("weekly", WEEKS_PER_YEAR, max(10, cfg.substeps_per_obs * 5)),
        ("monthly", MONTHS_PER_YEAR, max(21, cfg.substeps_per_obs * 21)),
    ]
    rows = []
    for idx, (name, ann, substeps) in enumerate(freqs):
        contract = ContractSpec.from_annualisation(1.0, ann)
        c = SimulationConfig(**{**asdict(cfg), "substeps_per_obs": substeps, "seed": cfg.seed + idx})
        res = run_pricing_pipeline(base, contract, c)
        rows.append(analysis_to_record(f"exp5_sampling_{name}", res))
    return pd.DataFrame(rows)


def run_experiment_6_grid(
    sigmas: Iterable[float] = (0.1, 0.3, 0.5, 1.0, 1.5),
    maturities: Iterable[float] = (1.0 / 12.0, 0.25, 1.0, 2.0),
    kappas: Iterable[float] = (1.0, 3.0, 6.0),
    sim_config: SimulationConfig | None = None,
) -> pd.DataFrame:
    """Experiment 6: Combined (sigma x T) parameter-space grid across kappa values."""
    base = default_base_params()
    cfg = sim_config or SimulationConfig()
    rows = []
    seed_offset = 0
    for kappa in kappas:
        for sigma in sigmas:
            for t_mat in maturities:
                p = HestonParams(kappa=kappa, theta=base.theta, sigma=sigma, rho=base.rho, v0=base.v0)
                contract = ContractSpec.from_annualisation(t_mat, TRADING_DAYS_PER_YEAR)
                c = SimulationConfig(**{**asdict(cfg), "seed": cfg.seed + seed_offset})
                seed_offset += 1
                res = run_pricing_pipeline(p, contract, c)
                rows.append(analysis_to_record("exp6_grid", res))
    return pd.DataFrame(rows)


def run_convergence_study(
    path_counts: Iterable[int] = (2_000, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000, 300_000),
    substeps_per_obs: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Section 9 benchmark check: MC strike and CI convergence vs path count."""
    base = default_base_params()
    contract = default_base_contract()
    rows = []
    for idx, n_paths in enumerate(path_counts):
        cfg = SimulationConfig(n_paths=n_paths, substeps_per_obs=substeps_per_obs, seed=seed + idx)
        res = run_pricing_pipeline(base, contract, cfg)
        rows.append(analysis_to_record("conv_paths", res))
    return pd.DataFrame(rows)


def run_timestep_sensitivity_study(
    substeps_list: Iterable[int] = (1, 2, 5, 10, 20),
    sigmas: Iterable[float] = (0.5, 1.5),
    n_paths: int = 100_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Section 7 & 9 check: sensitivity to Euler step size dt in base and high-sigma regimes."""
    base = default_base_params()
    contract = default_base_contract()
    rows = []
    idx = 0
    for sigma in sigmas:
        p = HestonParams(kappa=base.kappa, theta=base.theta, sigma=sigma, rho=base.rho, v0=base.v0)
        for substeps in substeps_list:
            cfg = SimulationConfig(n_paths=n_paths, substeps_per_obs=substeps, seed=seed + idx)
            idx += 1
            res = run_pricing_pipeline(p, contract, cfg)
            row = analysis_to_record(f"timestep_sigma_{sigma}", res)
            row["substeps_per_obs"] = substeps
            rows.append(row)
    return pd.DataFrame(rows)


def plot_error_vs_param(
    df: pd.DataFrame,
    x_col: str,
    x_label: str,
    title: str,
    out_path: Path,
) -> None:
    """Save a comparison plot of 1st-, 2nd-, and 3rd-order relative pricing errors."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df[x_col], df["err_1st_rel"] * 100.0, "o--", label="1st order (uncorrected)")
    ax.plot(df[x_col], df["err_2nd_rel"] * 100.0, "s-", label="2nd order")
    ax.plot(df[x_col], df["err_3rd_rel"] * 100.0, "^-", label="3rd order")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Relative pricing error (%)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
