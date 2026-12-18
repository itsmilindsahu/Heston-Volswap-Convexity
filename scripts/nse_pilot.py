#!/usr/bin/env python
"""Pilot volatility-swap approximation study using aligned NSE CSV data."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

# Direct script execution does not automatically include src/ on sys.path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from heston_volswap import (
    ContractSpec,
    HestonParams,
    SimulationConfig,
    gamma_approximation,
    lognormal_approximation,
    simulate_realised_variance,
)


TRADING_DAYS = 252
DT = 1.0 / TRADING_DAYS
TAU = 30.0 / 365.0


def read_nse_csv(path: Path, close_name: str) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"Missing required NSE data file: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f"Could not read NSE CSV {path}: {exc}") from exc
    date_col = next((c for c in df.columns if c.lower() == "date"), None)
    close_col = next((c for c in df.columns if c.lower() == close_name.lower()), None)
    if date_col is None or close_col is None:
        raise RuntimeError(f"{path} must contain Date and {close_name} columns")
    out = pd.DataFrame({"date": pd.to_datetime(df[date_col], errors="coerce"),
                        close_name: pd.to_numeric(df[close_col], errors="coerce")})
    out = out.dropna(subset=["date", close_name])
    out = out.sort_values("date").drop_duplicates("date", keep="last")
    return out


def align_data(nifty: pd.DataFrame, vix: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n = nifty.rename(columns={"Close": "nifty_close"})
    v = vix.rename(columns={"Close": "vix_close"})
    n_rows, v_rows = len(n), len(v)
    merged = n.merge(v, on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)
    gaps = int(merged["date"].diff().dt.days.gt(3).fillna(False).sum())
    report = {
        "nifty_rows": n_rows,
        "vix_rows": v_rows,
        "aligned_rows": len(merged),
        "range_start": merged["date"].min(),
        "range_end": merged["date"].max(),
        "calendar_gaps_gt_3_days": gaps,
        "nifty_only_dropped": int(n_rows - len(merged)),
        "vix_only_dropped": int(v_rows - len(merged)),
    }
    return merged, report


def calibrate(frame: pd.DataFrame) -> tuple[dict, np.ndarray, np.ndarray]:
    y = frame["vix_close"].to_numpy(dtype=float) / 100.0
    y2 = y * y
    phi = np.polyfit(y2[:-1], y2[1:], 1)[0]
    phi = float(np.clip(phi, 1e-6, 0.999999))
    kappa = -math.log(phi) * TRADING_DAYS
    theta = float(np.mean(y2))
    b = (1.0 - math.exp(-kappa * TAU)) / (kappa * TAU)
    a = theta * (1.0 - b)
    vt = np.maximum((y2 - a) / b, 0.0)
    floor_count = int(np.sum((y2 - a) / b < 0.0))

    phi_v = np.polyfit(vt[:-1], vt[1:], 1)[0]
    residual = vt[1:] - (np.polyval(np.polyfit(vt[:-1], vt[1:], 1), vt[:-1]))
    residual_var = float(np.var(residual, ddof=1))
    sigma = math.sqrt(max(residual_var, 0.0) / (float(np.mean(vt)) * DT))

    nifty_ret = np.diff(np.log(frame["nifty_close"].to_numpy(dtype=float)))
    if len(nifty_ret) != len(residual):
        raise RuntimeError("Nifty and variance residual lengths did not align")
    standardized = residual / np.sqrt(np.maximum(vt[:-1], 1e-12) * DT)
    rho = float(np.corrcoef(nifty_ret, standardized)[0, 1])
    rho = float(np.clip(rho, -0.999, 0.999))

    params = {
        "kappa": kappa, "theta": theta, "sigma": sigma, "rho": rho,
        "v0": float(vt[-1]), "b": b, "a": a, "phi": phi,
        "floor_count": floor_count, "floor_fraction": floor_count / len(vt),
    }
    return params, vt, residual


def calibrate_from_arrays(dates: pd.Series, nifty: np.ndarray, vix: np.ndarray,
                          residual_floor: bool = False) -> dict:
    y = vix / 100.0
    y2 = y * y
    phi = float(np.clip(np.polyfit(y2[:-1], y2[1:], 1)[0], 1e-6, 0.999999))
    kappa = -math.log(phi) * TRADING_DAYS
    theta = float(np.mean(y2))
    b = (1.0 - math.exp(-kappa * TAU)) / (kappa * TAU)
    a = theta * (1.0 - b)
    vt = (y2 - a) / b
    vt = np.maximum(vt, 0.0)
    coef = np.polyfit(vt[:-1], vt[1:], 1)
    residual = vt[1:] - np.polyval(coef, vt[:-1])
    sigma = math.sqrt(max(float(np.var(residual, ddof=1)), 0.0) /
                      (float(np.mean(vt)) * DT))
    nifty_ret = np.diff(np.log(nifty))
    standardized = residual / np.sqrt(np.maximum(vt[:-1], 1e-12) * DT)
    rho = float(np.clip(np.corrcoef(nifty_ret, standardized)[0, 1], -0.999, 0.999))
    return {"kappa": kappa, "theta": theta, "sigma": sigma, "rho": rho,
            "v0": float(vt[-1]), "b": b, "a": a}


def moving_block_bootstrap(frame: pd.DataFrame, n_boot: int = 400, block: int = 21,
                           seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(frame)
    rows = []
    for _ in range(n_boot):
        indices = []
        while len(indices) < n:
            start = rng.integers(0, n)
            indices.extend(range(start, min(start + block, n)))
        idx = np.asarray(indices[:n])
        sample = frame.iloc[idx].reset_index(drop=True)
        try:
            p = calibrate_from_arrays(sample["date"], sample["nifty_close"].to_numpy(),
                                      sample["vix_close"].to_numpy())
            rows.append({k: p[k] for k in ("kappa", "theta", "sigma", "rho")})
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
    return pd.DataFrame(rows)


def central_moment_strikes(rv: np.ndarray) -> dict:
    m = float(np.mean(rv))
    var = float(np.var(rv, ddof=1))
    third = float(np.mean((rv - m) ** 3))
    return {
        "mc": float(np.mean(np.sqrt(rv))),
        "2nd": math.sqrt(m) * (1.0 - var / (8.0 * m * m)),
        "3rd": math.sqrt(m) * (1.0 - var / (8.0 * m * m) +
                              third / (16.0 * m ** 3)),
        "lognormal": lognormal_approximation(m, var),
        "gamma": gamma_approximation(m, var),
    }


def run_mc_comparison(params: dict, base_frame: pd.DataFrame,
                      bootstrap: pd.DataFrame, root: Path) -> pd.DataFrame:
    vt = (base_frame["vix_close"].to_numpy(dtype=float) / 100.0) ** 2
    # Reconstruct v_t consistently with the calibration for the percentile points.
    theta, kappa = params["theta"], params["kappa"]
    b, a = params["b"], params["a"]
    vt = np.maximum((vt - a) / b, 0.0)

    sigma_lo, sigma_hi = np.percentile(bootstrap["sigma"], [2.5, 97.5])
    kappa_lo, kappa_hi = np.percentile(bootstrap["kappa"], [2.5, 97.5])
    scenarios = [
        ("latest", float(vt[-1]), params["sigma"], params["kappa"]),
        ("v10", float(np.percentile(vt, 10)), params["sigma"], params["kappa"]),
        ("v90", float(np.percentile(vt, 90)), params["sigma"], params["kappa"]),
        ("sigma_low", float(vt[-1]), float(sigma_lo), params["kappa"]),
        ("sigma_high", float(vt[-1]), float(sigma_hi), params["kappa"]),
        ("kappa_low", float(vt[-1]), params["sigma"], float(kappa_lo)),
        ("kappa_high", float(vt[-1]), params["sigma"], float(kappa_hi)),
    ]

    rows = []
    for months in (1, 3, 6, 12):
        maturity = months / 12.0
        n_obs = round(maturity * TRADING_DAYS)
        for scenario, v0, sigma, kappa in scenarios:
            p = HestonParams(kappa=kappa, theta=theta, sigma=sigma,
                             rho=params["rho"], v0=v0)
            contract = ContractSpec(maturity=n_obs / TRADING_DAYS, n_obs=n_obs)
            sim = simulate_realised_variance(
                p, contract,
                SimulationConfig(n_paths=200_000, substeps_per_obs=10,
                                 seed=4000 + months * 100 + len(rows),
                                 chunk_size=20_000, antithetic=True),
            )
            strikes = central_moment_strikes(sim.rv_d)
            mc_se = float(np.std(np.sqrt(sim.rv_d), ddof=1) /
                          math.sqrt(len(sim.rv_d)))
            for name in ("2nd", "3rd", "lognormal", "gamma"):
                diff = np.sqrt(sim.rv_d) - strikes[name]
                paired_mean = float(np.mean(diff))
                paired_se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
                rows.append({
                    "months": months, "scenario": scenario, "v0": v0,
                    "kappa": kappa, "theta": theta, "sigma": sigma, "rho": params["rho"],
                    "substeps_per_day": 10, "n_paths": 200_000,
                    "approximation": name,
                    "mc_strike": strikes["mc"], "mc_se": mc_se,
                    "approx_strike": strikes[name],
                    "error_vol": -paired_mean,
                    "error_bp": (-paired_mean) * 10000.0,
                    "paired_se": paired_se,
                    "error_se_bp": paired_se * 10000.0,
                })

    # Step-size sensitivity at the latest-v0 calibrated central case.
    for months in (1, 3, 6, 12):
        maturity = months / 12.0
        n_obs = round(maturity * TRADING_DAYS)
        p = HestonParams(kappa=params["kappa"], theta=theta, sigma=params["sigma"],
                         rho=params["rho"], v0=float(vt[-1]))
        contract = ContractSpec(maturity=n_obs / TRADING_DAYS, n_obs=n_obs)
        sensitivity = {}
        for substeps in (5, 10):
            sim = simulate_realised_variance(
                p, contract,
                SimulationConfig(n_paths=200_000, substeps_per_obs=substeps,
                                 seed=8000 + months * 10 + substeps,
                                 chunk_size=20_000, antithetic=True),
            )
            sensitivity[substeps] = central_moment_strikes(sim.rv_d)["mc"]
        rows.append({
            "months": months, "scenario": "timestep_sensitivity",
            "v0": float(vt[-1]), "kappa": params["kappa"], "theta": theta,
            "sigma": params["sigma"], "rho": params["rho"],
            "substeps_per_day": 5, "n_paths": 200_000,
            "approximation": "MC", "mc_strike": sensitivity[5],
            "mc_se": 0.0, "approx_strike": sensitivity[10],
            "error_vol": sensitivity[5] - sensitivity[10],
            "error_bp": (sensitivity[5] - sensitivity[10]) * 10000.0,
            "paired_se": 0.0, "error_se_bp": 0.0,
        })

    df = pd.DataFrame(rows)
    df.to_csv(root / "nse_mc_accuracy.csv", index=False)
    return df


def model_free_check(frame: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, dict]:
    frame = frame.sort_values("date").reset_index(drop=True)
    nifty = frame["nifty_close"].to_numpy(dtype=float)
    returns = np.diff(np.log(nifty))
    dates = frame["date"].iloc[1:].to_numpy()
    # 21 trading-day windows, annualised from the sum of squared log returns.
    rv = []
    window_dates = []
    vix_starts = []
    for start in range(0, len(returns) - 20, 21):
        end = start + 21
        rv.append(TRADING_DAYS / 21.0 * float(np.sum(returns[start:end] ** 2)))
        window_dates.append(frame["date"].iloc[start + 1])
        vix_starts.append(frame["vix_close"].iloc[start] / 100.0)
    rv = np.asarray(rv)
    m = float(np.mean(rv))
    var = float(np.var(rv, ddof=1))
    third = float(np.mean((rv - m) ** 3))
    sample_sqrt = float(np.mean(np.sqrt(rv)))
    strikes = {
        "2nd": math.sqrt(m) * (1.0 - var / (8.0 * m * m)),
        "3rd": math.sqrt(m) * (1.0 - var / (8.0 * m * m) +
                              third / (16.0 * m ** 3)),
        "lognormal": lognormal_approximation(m, var),
        "gamma": gamma_approximation(m, var),
    }

    rng = np.random.default_rng(2027)
    boot = {name: [] for name in ["sample_sqrt", "2nd", "3rd", "lognormal", "gamma"]}
    n = len(rv)
    block = 21
    for _ in range(500):
        idx = []
        while len(idx) < n:
            start = rng.integers(0, n)
            idx.extend(range(start, min(start + block, n)))
        sample = rv[np.asarray(idx[:n])]
        sm = float(np.mean(sample))
        sv = float(np.var(sample, ddof=1))
        st = float(np.mean((sample - sm) ** 3))
        boot["sample_sqrt"].append(float(np.mean(np.sqrt(sample))))
        boot["2nd"].append(math.sqrt(sm) * (1.0 - sv / (8.0 * sm * sm)))
        boot["3rd"].append(math.sqrt(sm) * (1.0 - sv / (8.0 * sm * sm) +
                                           st / (16.0 * sm ** 3)))
        boot["lognormal"].append(lognormal_approximation(sm, sv))
        boot["gamma"].append(gamma_approximation(sm, sv))

    rows = []
    for name in ("2nd", "3rd", "lognormal", "gamma"):
        ci = np.percentile(boot[name], [2.5, 97.5])
        diff_ci = np.percentile(np.asarray(boot[name]) - np.asarray(boot["sample_sqrt"]),
                                [2.5, 97.5])
        rows.append({
            "approximation": name, "approx_vol": strikes[name],
            "sample_sqrt_rv": sample_sqrt,
            "difference_vol": strikes[name] - sample_sqrt,
            "approx_ci_low": ci[0], "approx_ci_high": ci[1],
            "difference_ci_low": diff_ci[0], "difference_ci_high": diff_ci[1],
            "n_windows": n,
        })
    out = pd.DataFrame(rows)
    out.to_csv(root / "nse_model_free.csv", index=False)
    windows = pd.DataFrame({
        "window_start": window_dates,
        "india_vix_start": np.asarray(vix_starts) * 100.0,
        "realised_vol_after": np.sqrt(rv),
    })
    windows.to_csv(root / "nse_21d_windows.csv", index=False)
    return out, windows


def plot_results(mc: pd.DataFrame, windows: pd.DataFrame, root: Path) -> None:
    central = mc[(mc["scenario"] == "latest") & (mc["substeps_per_day"] == 10)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in central.groupby("approximation"):
        ax.errorbar(group["months"], group["error_bp"], yerr=group["error_se_bp"],
                    marker="o", capsize=3, label=name)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Maturity (months)")
    ax.set_ylabel("Approximation error (vol bp)")
    ax.set_title("NSE-calibrated Heston: error against Monte Carlo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "nse_mc_errors.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(windows["india_vix_start"], windows["realised_vol_after"] * 100.0,
               alpha=0.6)
    ax.set_xlabel("India VIX at window start (%)")
    ax.set_ylabel("Realised volatility in following 21 days (%)")
    ax.set_title("VIX vs subsequent realised volatility (VRP + forecast error)")
    fig.tight_layout()
    fig.savefig(root / "nse_vix_vs_realised.png", dpi=160)
    plt.close(fig)

    sensitivity = mc[mc["scenario"] == "timestep_sensitivity"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sensitivity["months"], sensitivity["mc_strike"], "o-", label="5 substeps/day")
    ax.plot(sensitivity["months"], sensitivity["approx_strike"], "s-", label="10 substeps/day")
    ax.set_xlabel("Maturity (months)")
    ax.set_ylabel("Monte Carlo volatility strike")
    ax.set_title("Time-step sensitivity (200k paths)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "nse_timestep_sensitivity.png", dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nifty", type=Path,
                        default=Path("data/nse/nifty50_daily.csv"))
    parser.add_argument("--vix", type=Path,
                        default=Path("data/nse/vix_daily.csv"))
    parser.add_argument("--n-bootstrap", type=int, default=400)
    args = parser.parse_args()

    if not args.nifty.is_absolute():
        args.nifty = Path.cwd() / args.nifty
    if not args.vix.is_absolute():
        args.vix = Path.cwd() / args.vix
    try:
        nifty = read_nse_csv(args.nifty, "Close")
        vix = read_nse_csv(args.vix, "Close")
    except RuntimeError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2
    if nifty.empty or vix.empty:
        print("STOP: one or both NSE CSV files contain no readable rows", file=sys.stderr)
        return 2

    frame, alignment = align_data(nifty, vix)
    if frame.empty:
        print("STOP: no overlapping NSE dates", file=sys.stderr)
        return 2

    root = Path.cwd() / "results" / "nse"
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([alignment]).to_csv(root / "nse_alignment.csv", index=False)

    params, vt, residual = calibrate(frame)
    bootstrap = moving_block_bootstrap(frame, n_boot=args.n_bootstrap)
    intervals = {}
    for name in ("kappa", "theta", "sigma", "rho"):
        lo, hi = np.percentile(bootstrap[name], [2.5, 97.5])
        intervals[name] = (float(lo), float(hi))

    pd.DataFrame([
        {"parameter": k, "estimate": params[k],
         "ci025": intervals[k][0], "ci975": intervals[k][1]}
        for k in ("kappa", "theta", "sigma", "rho")
    ]).to_csv(root / "nse_calibration.csv", index=False)

    mc = run_mc_comparison(params, frame, bootstrap, root)
    model_free, windows = model_free_check(frame, root)
    plot_results(mc, windows, root)

    print("NSE alignment:")
    print(pd.DataFrame([alignment]).to_string(index=False))
    print("Calibration:")
    print(pd.DataFrame([
        {"parameter": k, "estimate": params[k],
         "ci025": intervals[k][0], "ci975": intervals[k][1]}
        for k in ("kappa", "theta", "sigma", "rho")
    ]).to_string(index=False))
    print(f"Variance-state flooring: {params['floor_count']} / {len(vt)} "
          f"({params['floor_fraction']:.2%})")
    print("Model-free 21-day windows:")
    print(model_free.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
