"""Integration tests for the Heston Monte Carlo engine and volatility swap pricing."""

import math

import pytest

from heston_volswap import (
    SimulationConfig,
    default_base_contract,
    default_base_params,
    gamma_approximation,
    lognormal_approximation,
    expected_squared_return_window,
    run_pricing_pipeline,
    simulate_window_r2,
)


def test_section5_window_mc_agrees_with_closed_form() -> None:
    """Section 5 check: MC E[R^2] over [0.1, 0.1 + 1/12] agrees with closed form 0.0039375."""
    params = default_base_params()
    cf = expected_squared_return_window(params, start_time=0.1, tau=1.0 / 12.0)
    mc = simulate_window_r2(
        params,
        start_time=0.1,
        tau=1.0 / 12.0,
        n_paths=60_000,
        dt=1.0 / 2520.0,
        seed=42,
    )
    assert abs(mc.mean_r2 - cf) <= 3.5 * mc.std_err


def test_base_pipeline_cir_and_convexity_correction() -> None:
    """Validate CIR moments, discrete K_d agreement, and Taylor convexity improvements."""
    params = default_base_params()
    contract = default_base_contract()
    sim_cfg = SimulationConfig(n_paths=50_000, substeps_per_obs=10, seed=7)

    res = run_pricing_pipeline(params, contract, sim_cfg)

    # 1. CIR mean & variance validation
    assert res.cir_validation.max_rel_mean_err < 0.01
    assert res.cir_validation.max_rel_var_err < 0.03

    # 2. Simulated E[RV_d] agrees with closed-form K_d
    assert abs(res.rv_moments.mc_mean - res.rv_moments.analytic_kd) <= 3.5 * res.rv_moments.mc_mean_se

    # 3. Jensen's inequality: K_vol_MC < sqrt(K_d)
    assert res.mc_vol_strike < res.order_1.strike
    assert res.convexity_adj_mc > 0.0

    # 4. 2nd- and 3rd-order Taylor corrections beat uncorrected 1st-order strike
    assert res.order_2.abs_error < res.order_1.abs_error
    assert res.order_3.abs_error < res.order_1.abs_error
    assert math.isfinite(res.third_to_second_ratio)


def test_signed_error_is_negative_paired_diff_mean() -> None:
    """The reported signed error is truncation error, not approx-minus-MC noise."""
    params = default_base_params()
    contract = default_base_contract()
    sim_cfg = SimulationConfig(n_paths=20_000, substeps_per_obs=10, seed=31)

    res = run_pricing_pipeline(params, contract, sim_cfg)

    assert res.order_1.signed_error == pytest.approx(-res.order_1.paired_diff_mean)
    assert res.order_2.signed_error == pytest.approx(-res.order_2.paired_diff_mean)
    assert res.order_3.signed_error == pytest.approx(-res.order_3.paired_diff_mean)


def test_lognormal_and_gamma_approximations() -> None:
    """Check moment approximations against their analytic definitions."""
    m = 0.04
    v = 0.0004
    x = v / (m * m)

    assert lognormal_approximation(m, v) == pytest.approx(
        math.sqrt(m) * (1.0 + x) ** (-0.125)
    )
    assert math.isfinite(gamma_approximation(m, v))
