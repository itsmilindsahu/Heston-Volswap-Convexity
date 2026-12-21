#!/usr/bin/env python
"""How much do the NSE results depend on the sigma estimator?"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from nse_pilot import (DT, TRADING_DAYS, align_data, calibrate, central_moment_strikes,
                       read_nse_csv)
from heston_volswap import (ContractSpec, HestonParams, SimulationConfig,
                            simulate_realised_variance)

ROOT = Path(__file__).resolve().parents[1]


def sigma_estimates(v: np.ndarray, residual: np.ndarray, theta: float) -> dict:
    """v is the variance state at the start of each transition."""
    ok = v > 0
    z2 = residual[ok] ** 2 / (v[ok] * DT)
    keep = residual ** 2 <= np.quantile(residual ** 2, 0.99)
    away = v > 0.25 * theta
    return {
        "pooled (baseline)": math.sqrt(np.var(residual, ddof=1) / (v.mean() * DT)),
        "pooled, top 1% residuals removed": math.sqrt(np.mean(residual[keep] ** 2) / (v[keep].mean() * DT)),
        "standardised, all v > 0": math.sqrt(z2.mean()),
        "standardised, v > theta/4": math.sqrt(np.mean(residual[away] ** 2 / (v[away] * DT))),
        # 0.4549 is the median of a chi-square(1) variable
        "median of standardised": math.sqrt(np.median(z2) / 0.4549),
    }


def main() -> None:
    nifty = read_nse_csv(ROOT / "data/nse/nifty50_daily.csv", "Close")
    vix = read_nse_csv(ROOT / "data/nse/vix_daily.csv", "Close")
    frame, _ = align_data(nifty, vix)
    p, vt, residual = calibrate(frame)

    rows = []
    for label, sigma in sigma_estimates(vt[:-1], residual, p["theta"]).items():
        for months in (1, 3, 6, 12):
            n_obs = round(months * TRADING_DAYS / 12)
            sim = simulate_realised_variance(
                HestonParams(kappa=p["kappa"], theta=p["theta"], sigma=sigma,
                             rho=p["rho"], v0=float(vt[-1])),
                ContractSpec(maturity=n_obs / TRADING_DAYS, n_obs=n_obs),
                SimulationConfig(n_paths=200_000, substeps_per_obs=10,
                                 seed=4000 + months * 100, chunk_size=20_000,
                                 antithetic=True))
            strikes = central_moment_strikes(sim.rv_d)
            row = {"estimator": label, "sigma": sigma, "months": months, "mc_strike": strikes["mc"]}
            for name in ("2nd", "3rd", "lognormal", "gamma"):
                row[f"{name}_error_bp"] = (strikes[name] - strikes["mc"]) * 1e4
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/nse/nse_sigma_sensitivity.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
