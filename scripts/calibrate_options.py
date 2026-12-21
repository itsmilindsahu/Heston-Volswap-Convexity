#!/usr/bin/env python
"""Calibrate Heston to one day of European index option prices (e.g. Nifty).

Input CSV (one trade date): expiry_years, strike, option_type (CE/PE), price
Forward and discount factor are implied per expiry from put-call parity, so
each expiry needs calls and puts at 3 or more common strikes.

    python scripts/calibrate_options.py data/nse/option_chain.csv
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import roots_legendre
from scipy.stats import norm

NAMES = ("kappa", "theta", "sigma", "rho", "v0")
LOWER = np.array([0.05, 0.001, 0.05, -0.99, 0.001])
UPPER = np.array([30.0, 0.5, 5.0, 0.50, 1.0])
STARTS = ((3.0, 0.04, 0.5, -0.5, 0.02), (8.0, 0.05, 1.5, -0.4, 0.03),
          (1.0, 0.08, 1.0, -0.7, 0.04))

_GL_X, _GL_W = roots_legendre(32)


def char_fn(u, T, kappa, theta, sigma, rho, v0):
    """E[exp(iu ln(S_T/F))], 'little trap' form."""
    iu = 1j * u
    b = kappa - rho * sigma * iu
    d = np.sqrt(b * b + sigma**2 * (iu + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = kappa * theta / sigma**2 * ((b - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / sigma**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


@lru_cache(maxsize=128)
def _panel_nodes(end: float, frequency: float):
    """Composite Gauss-Legendre nodes, resolving the largest strike frequency."""
    edges = [0.0, 1.0]
    while edges[-1] < end:
        right = min(2 * edges[-1], end)
        count = max(1, int(np.ceil((right - edges[-1]) * frequency / 24)))
        if len(edges) + count > 100_000:
            raise ArithmeticError("Heston integration requires too many panels")
        edges.extend(np.linspace(edges[-1], right, count + 1)[1:])
    if len(edges) > 100_000:
        raise ArithmeticError("Heston integration requires too many panels")
    edges = np.asarray(edges)
    half = np.diff(edges)[:, None] / 2
    mid = (edges[1:] + edges[:-1])[:, None] / 2
    return (mid + half * _GL_X).ravel(), (half * _GL_W).ravel()


def _integration_limit(params, T, integrated_variance):
    """Extend the contour until both characteristic functions have decayed."""
    end = 300.0
    while True:
        h = abs(char_fn(end - 0.5j, T, *params))
        b = np.exp(-0.5 * integrated_variance * (end**2 + 0.25))
        if not np.isfinite(h):
            raise ArithmeticError("Nonfinite Heston characteristic function")
        if max(h, b) < 1e-12:
            return end
        end *= 2
        if end > 1e7:
            raise ArithmeticError("Heston integration tail did not decay")


def heston_prices(params, F, disc, T, strikes, is_call):
    """Lewis integral with a Black control variate and a decaying tail."""
    strikes = np.asarray(strikes, dtype=float)
    kappa, theta, sigma, rho, v0 = params
    variance = theta * T + (v0 - theta) * (-np.expm1(-kappa * T)) / kappa
    end = _integration_limit(params, T, variance)
    k = np.log(F / strikes)
    # Round the frequency upward so cached grids always resolve every strike.
    frequency = float(np.ceil(np.max(np.abs(k)) * 20) / 20)
    u, w = _panel_nodes(end, frequency)
    z = u - 0.5j
    difference = char_fn(z, T, *params) - np.exp(-0.5 * variance * (z*z + 1j*z))
    weighted = difference * w / (u*u + 0.25)
    correction = np.empty(len(strikes))
    for start in range(0, len(strikes), 256):
        phase = np.exp(1j * np.outer(k[start:start+256], u))
        correction[start:start+256] = np.real(phase @ weighted)
    # Price OTM options directly to avoid subtracting nearly equal ITM prices.
    s = np.sqrt(variance)
    d1 = k / s + 0.5 * s
    d2 = d1 - s
    otm_call = F * norm.cdf(d1) - strikes * norm.cdf(d2)
    otm_put = strikes * norm.cdf(-d2) - F * norm.cdf(-d1)
    black = np.where(is_call, otm_call, otm_put) * disc
    return black - disc * np.sqrt(F * strikes) / np.pi * correction


def black_price(F, K, disc, T, vol, is_call):
    s = vol * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    call = disc * (F * norm.cdf(d1) - K * norm.cdf(d1 - s))
    return np.where(is_call, call, call - disc * (F - K))


def implied_vol(price, F, K, disc, T, is_call):
    lo, hi = np.full(len(K), 1e-4), np.full(len(K), 5.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        low = black_price(F, K, disc, T, mid, is_call) < price
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return 0.5 * (lo + hi)


def prepare(chain: pd.DataFrame, moneyness: float = 0.15) -> list:
    """Per expiry: parity forward, then liquid OTM quotes with their vegas."""
    chain = chain[chain["price"] > 0].copy()
    chain["option_type"] = chain["option_type"].str.upper()
    slices = []
    for T, g in chain.groupby("expiry_years"):
        wide = g.pivot_table(index="strike", columns="option_type", values="price")
        if not {"CE", "PE"} <= set(wide.columns) or len(wide.dropna()) < 3:
            continue
        wide = wide.dropna()
        diff = wide["CE"] - wide["PE"]
        near = diff.abs().sort_values().index[:10]  # near the money
        slope, intercept = np.polyfit(near.to_numpy(float), diff.loc[near], 1)
        disc, F = -slope, -intercept / slope
        otm = np.where(g["option_type"] == "CE", g["strike"] >= F, g["strike"] < F)
        g = g[otm & (np.abs(np.log(g["strike"] / F)) <= moneyness)]
        if g.empty:
            continue
        K = g["strike"].to_numpy(float)
        price = g["price"].to_numpy(float)
        is_call = (g["option_type"] == "CE").to_numpy()
        iv = implied_vol(price, F, K, disc, T, is_call)
        good = (iv > 0.02) & (iv < 2.0)
        K, price, is_call, iv = K[good], price[good], is_call[good], iv[good]
        d1 = np.log(F / K) / (iv * np.sqrt(T)) + 0.5 * iv * np.sqrt(T)
        vega = disc * F * norm.pdf(d1) * np.sqrt(T)
        slices.append(dict(T=float(T), F=F, disc=disc, K=K, price=price,
                           is_call=is_call, vega=np.maximum(vega, 1e-4 * F * np.sqrt(T))))
    if not slices:
        raise ValueError("No usable expiry: need matching CE and PE strikes")
    return slices


def residuals(params, slices):
    """Price error / vega, which is approximately the implied-vol error."""
    return np.concatenate([
        (heston_prices(params, s["F"], s["disc"], s["T"], s["K"], s["is_call"])
         - s["price"]) / s["vega"] for s in slices])


def calibrate_chain(chain: pd.DataFrame) -> tuple[dict, float, int]:
    slices = prepare(chain)
    fits = [least_squares(residuals, x0, bounds=(LOWER, UPPER), args=(slices,),
                          loss="soft_l1", f_scale=0.01, x_scale=(2, 0.02, 0.5, 0.2, 0.02))
            for x0 in STARTS]
    best = min(fits, key=lambda f: f.cost)
    rmse = float(np.sqrt(np.mean(best.fun**2)))
    return dict(zip(NAMES, map(float, best.x))), rmse, best.fun.size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("chain", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/nse/nse_option_calibration.csv"))
    args = ap.parse_args()
    params, rmse, n = calibrate_chain(pd.read_csv(args.chain))
    at_bound = [k for k, x, lo, hi in zip(NAMES, params.values(), LOWER, UPPER)
                if min(x - lo, hi - x) < 1e-3 * (hi - lo)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**params, "iv_rmse": rmse, "n_quotes": n}]).to_csv(args.out, index=False)
    print(params)
    print(f"Price/vega RMSE {rmse * 100:.2f} vol points on {n} quotes")
    if at_bound:
        print("WARNING: parameters at a bound:", ", ".join(at_bound))


if __name__ == "__main__":
    main()
