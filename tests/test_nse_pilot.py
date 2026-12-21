"""Regression tests for the NSE pilot calibration."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nse_pilot as P  # noqa: E402


def _frame():
    n = P.read_nse_csv(ROOT / "data/nse/nifty50_daily.csv", "Close")
    v = P.read_nse_csv(ROOT / "data/nse/vix_daily.csv", "Close")
    return P.align_data(n, v)[0]


def test_bootstrap_intervals_contain_estimates():
    frame = _frame()
    params = P.calibrate(frame)[0]
    boot = P.moving_block_bootstrap(frame, n_boot=200)
    for name in ("kappa", "theta", "sigma", "rho"):
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        assert lo <= params[name] <= hi, name


def test_floored_states_do_not_drive_rho():
    assert -0.6 < P.calibrate(_frame())[0]["rho"] < -0.2


def test_antithetic_se_of_perfectly_offsetting_pairs_is_zero():
    x = np.array([1.0, 2.0, -1.0, -2.0] * 3)
    assert P.antithetic_se(x, 4) == 0.0
