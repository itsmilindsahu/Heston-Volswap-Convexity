"""Command-line entry point for Heston volatility swap convexity studies."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .closed_form import expected_squared_return_window, solve_a2_c2_ode, window_coefficients
from .experiments import (
    run_convergence_study,
    run_experiment_1_vol_of_vol,
    run_experiment_2_maturity,
    run_experiment_3_mean_reversion,
    run_experiment_4_correlation,
    run_experiment_5_sampling_frequency,
    run_experiment_6_grid,
    run_timestep_sensitivity_study,
)
from .params import SimulationConfig, default_base_contract, default_base_params
from .plotting import (
    plot_2d_accuracy_heatmaps,
    plot_2nd_vs_3rd_correction,
    plot_approx_vs_mc,
    plot_convergence_and_timestep,
    plot_error_vs_maturity,
    plot_error_vs_sigma,
    plot_sampling_frequency,
)
from .pricing import run_pricing_pipeline
from .simulator import simulate_window_r2


def print_week1_and_pricing_report(n_paths: int = 300_000, substeps: int = 10, seed: int = 42) -> None:
    """Run the Section 5 verification check and base-case volatility swap pricing."""
    params = default_base_params()
    contract = default_base_contract()
    sim_cfg = SimulationConfig(n_paths=n_paths, substeps_per_obs=substeps, seed=seed)

    # 1. Section 5 check: 1-month window (tau = 1/12) starting at t = 0.1
    tau_1m = 1.0 / 12.0
    t_start = 0.1
    cf_r2 = expected_squared_return_window(params, start_time=t_start, tau=tau_1m)
    mc_win = simulate_window_r2(params, start_time=t_start, tau=tau_1m, n_paths=n_paths, dt=1.0 / 2520.0, seed=seed)
    coeffs = window_coefficients(params, tau_1m)
    a2_ode, c2_ode = solve_a2_c2_ode(params, tau_1m)

    print("=== Section 5 Regression Check (1-month window starting at t = 0.1) ===")
    print(f"Closed-form E[R^2]:   {cf_r2:.7f}")
    print(f"Monte Carlo E[R^2]:   {mc_win.mean_r2:.7f} +/- {mc_win.std_err:.7f} ({mc_win.n_paths:,} paths, {mc_win.runtime_seconds:.2f}s)")
    print(f"a2 closed-form vs ODE:{coeffs.a2:.12e} vs {a2_ode:.12e} (diff={abs(coeffs.a2 - a2_ode):.2e})")
    print(f"C2 closed-form vs ODE:{coeffs.c2:.12e} vs {c2_ode:.12e} (diff={abs(coeffs.c2 - c2_ode):.2e})")
    print()

    # 2. Base-case full pipeline (T=0.25, daily sampling N=63)
    res = run_pricing_pipeline(params, contract, sim_cfg)
    print("=== Base Case Pipeline (T = 0.25y, N = 63 daily, Feller ratio = "
          f"{params.feller_ratio:.3f}) ===")
    print(f"Continuous K_var(T):  {res.rv_moments.continuous_kvar:.6f}  (vol: {res.rv_moments.continuous_kvar**0.5:.6f})")
    print(f"Discrete K_d (exact): {res.rv_moments.analytic_kd:.6f}  (sqrt(K_d): {res.order_1.strike:.6f})")
    print(f"MC mean(RV_d):        {res.rv_moments.mc_mean:.6f} +/- {res.rv_moments.mc_mean_se:.6f}")
    print(f"RV_d std / rel_std:   {res.rv_moments.std_dev:.6f} / {res.rv_moments.relative_std:.4f}")
    print(f"RV_d skewness / kurt: {res.rv_moments.skewness:.4f} / {res.rv_moments.excess_kurtosis:.4f}")
    print()
    print("--- Volatility Swap Pricing ---")
    print(f"Pricing A (MC exact): {res.mc_vol_strike:.6f} +/- {res.mc_vol_se:.6f} "
          f"(95% CI: [{res.mc_vol_ci95[0]:.6f}, {res.mc_vol_ci95[1]:.6f}])")
    for label, r in [("1st order (uncorr)", res.order_1), ("2nd order Taylor", res.order_2), ("3rd order Taylor", res.order_3)]:
        print(
            f"Pricing B ({label}): {r.strike:.6f} | err={r.signed_error:+.6f} "
            f"({r.rel_error * 100:.3f}%) | paired_SE={r.paired_diff_se:.6f}"
        )
    print(f"Convexity adj (MC):   {res.convexity_adj_mc:.6f} ({res.convexity_adj_mc / res.order_1.strike * 100:.3f}% of sqrt(K_d))")
    print(f"3rd/2nd term ratio:   {res.third_to_second_ratio:.4f} | Validity: {res.validity_status}")
    print(
        f"CIR validation at T={res.cir_validation.final_time:.2f}: "
        f"E[v_T] MC={res.cir_validation.final_mc_mean:.6f} vs CIR={res.cir_validation.final_cir_mean:.6f} "
        f"(max rel err {res.cir_validation.max_rel_mean_err * 100:.3f}%); "
        f"Var[v_T] MC={res.cir_validation.final_mc_var:.6e} vs CIR={res.cir_validation.final_cir_var:.6e} "
        f"(max rel err {res.cir_validation.max_rel_var_err * 100:.3f}%)"
    )
    print(f"Simulation runtime:   {res.sim_runtime_seconds:.2f}s (Taylor: {res.taylor_runtime_seconds:.4f}s)")


def generate_all_figures(
    df1: "pd.DataFrame",
    df2: "pd.DataFrame",
    df3: "pd.DataFrame",
    df4: "pd.DataFrame",
    df5: "pd.DataFrame",
    df6: "pd.DataFrame",
    df_conv: "pd.DataFrame",
    df_ts: "pd.DataFrame",
    fig_dir: Path,
) -> None:
    """Render all Section 8 publication-quality figures into `fig_dir`."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_approx_vs_mc(df1, df2, fig_dir / "fig1_approx_vs_mc.png")
    plot_error_vs_sigma(df1, fig_dir / "fig2_error_vs_sigma.png")
    plot_error_vs_maturity(df2, fig_dir / "fig3_error_vs_maturity.png")
    plot_sampling_frequency(df5, fig_dir / "fig4_sampling_frequency.png")
    plot_2nd_vs_3rd_correction(df3, df4, fig_dir / "fig5_2nd_vs_3rd_correction.png")
    plot_2d_accuracy_heatmaps(
        df6,
        fig_dir / "fig6a_2d_error_heatmaps.png",
        fig_dir / "fig6b_validity_map.png",
    )
    plot_convergence_and_timestep(df_conv, df_ts, fig_dir / "fig7_convergence_and_timestep.png")


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description="Heston Volatility Swap Convexity Study CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Run Section 5 check and base-case pricing benchmark")
    p_check.add_argument("--n-paths", type=int, default=300_000)
    p_check.add_argument("--substeps", type=int, default=10)
    p_check.add_argument("--seed", type=int, default=42)

    p_exp = sub.add_parser("experiments", help="Run Experiments 1-6 + convergence checks and export CSVs + plots")
    p_exp.add_argument("--n-paths", type=int, default=100_000)
    p_exp.add_argument("--substeps", type=int, default=10)
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--out-dir", type=Path, default=Path("results"))

    p_plot = sub.add_parser("replot", help="Re-render figures from existing CSVs in --out-dir")
    p_plot.add_argument("--out-dir", type=Path, default=Path("results"))

    args = parser.parse_args()
    if args.command == "check":
        print_week1_and_pricing_report(n_paths=args.n_paths, substeps=args.substeps, seed=args.seed)
    elif args.command == "experiments":
        cfg = SimulationConfig(n_paths=args.n_paths, substeps_per_obs=args.substeps, seed=args.seed)
        out = args.out_dir
        out.mkdir(parents=True, exist_ok=True)
        df1 = run_experiment_1_vol_of_vol(sim_config=cfg)
        df2 = run_experiment_2_maturity(sim_config=cfg)
        df3 = run_experiment_3_mean_reversion(sim_config=cfg)
        df4 = run_experiment_4_correlation(sim_config=cfg)
        df5 = run_experiment_5_sampling_frequency(sim_config=cfg)
        df6 = run_experiment_6_grid(sim_config=cfg)
        df_conv = run_convergence_study(substeps_per_obs=args.substeps, seed=args.seed)
        df_ts = run_timestep_sensitivity_study(n_paths=args.n_paths, seed=args.seed)

        for name, df in [
            ("exp1_sigma", df1),
            ("exp2_maturity", df2),
            ("exp3_kappa", df3),
            ("exp4_rho", df4),
            ("exp5_sampling", df5),
            ("exp6_grid", df6),
            ("conv_paths", df_conv),
            ("timestep_sensitivity", df_ts),
        ]:
            df.to_csv(out / f"{name}.csv", index=False)

        generate_all_figures(df1, df2, df3, df4, df5, df6, df_conv, df_ts, out / "figures")
        print(f"Saved experiment CSVs and 8 figures to {out.resolve()}")
    elif args.command == "replot":
        out = args.out_dir
        generate_all_figures(
            pd.read_csv(out / "exp1_sigma.csv"),
            pd.read_csv(out / "exp2_maturity.csv"),
            pd.read_csv(out / "exp3_kappa.csv"),
            pd.read_csv(out / "exp4_rho.csv"),
            pd.read_csv(out / "exp5_sampling.csv"),
            pd.read_csv(out / "exp6_grid.csv"),
            pd.read_csv(out / "conv_paths.csv"),
            pd.read_csv(out / "timestep_sensitivity.csv"),
            out / "figures",
        )
        print(f"Re-rendered 8 figures in {(out / 'figures').resolve()}")


if __name__ == "__main__":
    main()
