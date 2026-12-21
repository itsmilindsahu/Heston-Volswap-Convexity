import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibrate_options import black_price, calibrate_chain, heston_prices

TRUE = (4.0, 0.04, 0.8, -0.5, 0.02)


def test_short_expiry_prices_match_independent_quadrature():
    import calibrate_options as c

    params = (30.0, 0.016481, 1.485424, -0.296282, 0.012961)
    F, T = 24000.0, 7 / 365
    strikes = F * np.exp(np.array([-0.15, -0.125, 0.0, 0.075, 0.15]))
    calls = strikes >= F
    prices = heston_prices(params, F, 1.0, T, strikes, calls)

    def integrand(u):
        return c.char_fn(u - 0.5j, T, *params) / (u*u + 0.25)

    for strike, is_call, price in zip(strikes, calls, prices):
        k = np.log(F / strike)
        real = quad(lambda u: integrand(u).real, 0, 10000, weight="cos",
                    wvar=k, epsabs=1e-13, limit=500)[0]
        imag = quad(lambda u: integrand(u).imag, 0, 10000, weight="sin",
                    wvar=k, epsabs=1e-13, limit=500)[0]
        call = F - np.sqrt(F * strike) / np.pi * (real - imag)
        reference = call if is_call else call - (F - strike)
        assert price > 0
        assert np.isclose(price, reference, rtol=0, atol=1e-8)


def test_small_vol_of_vol_matches_black():
    K, call = np.array([90.0, 100.0, 110.0]), np.array([True] * 3)
    heston = heston_prices((3.0, 0.04, 1e-3, 0.0, 0.04), 100.0, 0.98, 0.5, K, call)
    assert np.allclose(heston, black_price(100.0, K, 0.98, 0.5, 0.2, call), atol=1e-4)


def test_recovers_known_parameters():
    rows = []
    for T in (1 / 12, 0.25, 0.5, 1.0):
        F, disc = 24000 * np.exp(0.06 * T), np.exp(-0.065 * T)
        K = np.arange(21000.0, 28001.0, 250.0)
        for kind in ("CE", "PE"):
            price = heston_prices(TRUE, F, disc, T, K, np.full(len(K), kind == "CE"))
            rows += [dict(expiry_years=T, strike=k, option_type=kind, price=p)
                     for k, p in zip(K, price)]
    fit, rmse, _ = calibrate_chain(pd.DataFrame(rows))
    assert rmse < 1e-4
    assert np.allclose(list(fit.values()), TRUE, rtol=0.03)
