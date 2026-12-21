"""Analyse a local observed NIFTY snapshot and its calibrated swap strikes."""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import calibrate_options as calibration
from extract_nse_snapshot import extract_snapshot
from nse_pilot import antithetic_se, central_moment_strikes
from heston_volswap import ContractSpec, HestonParams, SimulationConfig, simulate_realised_variance


def quote_diagnostics(raw):
    """Parity residuals against the same near-ATM regression as prepare()."""
    rows = []
    for expiry, group in raw.groupby("expiry"):
        traded = group[group["included"]]
        wide = traded.pivot(index="StrkPric", columns="OptnTp", values="ClsPric")
        row = dict(expiry=str(expiry.date()), raw_quotes=len(group),
                   zero_closes=int(group.zero_close.sum()),
                   no_trade=int(group.no_trade.sum()),
                   expired=int(group.expired.sum()), included=len(traded),
                   pairs=0, discount=np.nan, forward=np.nan,
                   parity_rmse_near=np.nan, parity_rmse_all=np.nan)
        if {"CE", "PE"} <= set(wide.columns):
            wide = wide.dropna()
            row["pairs"] = len(wide)
            if len(wide) >= 3:
                diff = wide.CE - wide.PE
                near = diff.abs().sort_values().index[:10]
                slope, intercept = np.polyfit(near.to_numpy(float), diff.loc[near], 1)
                errors = diff - (intercept + slope * wide.index.to_numpy(float))
                row.update(discount=-slope, forward=-intercept / slope,
                           parity_rmse_near=float(np.sqrt(np.mean(errors.loc[near] ** 2))),
                           parity_rmse_all=float(np.sqrt(np.mean(errors ** 2))))
        rows.append(row)
    return pd.DataFrame(rows)


def volatility_report(chain, params, date, out):
    slices = calibration.prepare(chain)
    quotes, summaries = [], []
    for s in slices:
        market = calibration.implied_vol(s["price"], s["F"], s["K"], s["disc"],
                                         s["T"], s["is_call"])
        model_price = calibration.heston_prices(params, s["F"], s["disc"], s["T"],
                                                 s["K"], s["is_call"])
        intrinsic = s["disc"] * np.maximum(
            np.where(s["is_call"], s["F"] - s["K"], s["K"] - s["F"]), 0)
        upper = s["disc"] * np.where(s["is_call"], s["F"], s["K"])
        valid = (model_price > intrinsic) & (model_price < upper)
        model = np.full(len(market), np.nan)
        model[valid] = calibration.implied_vol(model_price[valid], s["F"], s["K"][valid],
                                                s["disc"], s["T"], s["is_call"][valid])
        expiry = (date + pd.Timedelta(days=round(s["T"] * 365))).date().isoformat()
        quotes.append(pd.DataFrame(dict(expiry=expiry, strike=s["K"],
            option_type=np.where(s["is_call"], "CE", "PE"), price=s["price"],
            market_iv=market, model_iv=model, model_price=model_price)))
        summaries.append(dict(expiry=expiry, quotes=len(market), invalid_model_iv=int((~valid).sum()),
            iv_rmse=float(np.sqrt(np.mean((model[valid] - market[valid]) ** 2))) if valid.any() else np.nan,
            price_vega_rmse=float(np.sqrt(np.mean(((model_price - s["price"]) / s["vega"]) ** 2)))))
    q = pd.concat(quotes, ignore_index=True)
    q.to_csv(out / "nse_option_iv.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "nse_option_iv_summary.csv", index=False)
    expiries = list(q.expiry.unique())
    fig, axes = plt.subplots(math.ceil(len(expiries) / 3), 3, figsize=(13, 3.4 * math.ceil(len(expiries) / 3)),
                             squeeze=False)
    for ax, expiry in zip(axes.flat, expiries):
        g = q[q.expiry == expiry].sort_values("strike")
        ax.scatter(g.strike, 100 * g.market_iv, s=10, label="Market")
        ax.plot(g.strike, 100 * g.model_iv, linewidth=1.5, label="Heston")
        ax.set(title=expiry, xlabel="Strike", ylabel="IV (%)")
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(expiries):]:
        ax.set_visible(False)
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(out / "nse_option_iv.png", dpi=150)
    plt.close(fig)


def monte_carlo(params, out):
    p = HestonParams(**params)
    rows = []
    for months in (1, 3, 6, 12):
        n = round(252 * months / 12)
        contract = ContractSpec(maturity=n / 252, n_obs=n)
        sim = simulate_realised_variance(p, contract, SimulationConfig(
            n_paths=200_000, substeps_per_obs=10, seed=9100 + months,
            chunk_size=20_000, antithetic=True))
        strikes = central_moment_strikes(sim.rv_d)
        se = antithetic_se(np.sqrt(sim.rv_d), 20_000)
        for method in ("2nd", "3rd", "lognormal", "gamma"):
            rows.append(dict(months=months, method=method, mc=strikes["mc"], mc_se=se,
                             strike=strikes[method], error_bp=10000 * (strikes[method] - strikes["mc"])))
        print(f"Completed {months} months in {sim.runtime_seconds:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(out / "nse_option_mc.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--skip-mc", action="store_true")
    args = parser.parse_args()
    out = ROOT / "results/nse"
    out.mkdir(parents=True, exist_ok=True)
    chain, raw, date = extract_snapshot(args.source)
    saved = pd.read_csv(ROOT / "data/nse/option_chain.csv")
    if not np.allclose(chain[["expiry_years", "strike", "price"]], saved[["expiry_years", "strike", "price"]]) or not chain.option_type.equals(saved.option_type):
        raise ValueError("Saved chain differs from source snapshot")
    quote_diagnostics(raw).to_csv(out / "nse_option_data_check.csv", index=False)
    p = pd.read_csv(out / "nse_option_calibration.csv").iloc[0]
    params = {name: float(p[name]) for name in calibration.NAMES}
    volatility_report(saved, [params[name] for name in calibration.NAMES], date, out)
    if not args.skip_mc:
        monte_carlo(params, out)


if __name__ == "__main__":
    main()
