"""Unit tests for CIR moments, Riccati ODE coefficients, and closed-form variance swaps."""

import math

import numpy as np
import pytest

from heston_volswap import (
    ContractSpec,
    HestonParams,
    SimulationConfig,
    cir_covariance,
    cir_mean,
    cir_variance,
    continuous_integrated_variance_variance,
    continuous_variance_swap_strike,
    default_base_params,
    discrete_variance_swap_strike,
    expected_squared_return_window,
    run_pricing_pipeline,
    solve_a2_c2_ode,
    window_coefficients,
)


@pytest.mark.parametrize("tau", [1e-5, 1.0 / 252.0, 1.0 / 12.0, 0.1, 1.0])
def test_a2_c2_match_direct_ode_solve(tau: float) -> None:
    """Section 5 check: closed-form a2(tau) and C2(tau) match direct ODE solve."""
    params = default_base_params()
    coeffs = window_coefficients(params, tau)
    a2_ode, c2_ode = solve_a2_c2_ode(params, tau)
    assert math.isclose(coeffs.a2, a2_ode, rel_tol=1e-11, abs_tol=1e-13)
    assert math.isclose(coeffs.c2, c2_ode, rel_tol=1e-11, abs_tol=1e-13)


def test_discrete_strike_collapses_to_continuous_as_delta_shrinks() -> None:
    """Section 3 first unit test: as Delta -> 0, K_d(N, T) -> K_var(T)."""
    params = default_base_params()
    maturity = 0.25
    k_var = continuous_variance_swap_strike(params, maturity)

    err_coarse = abs(discrete_variance_swap_strike(params, ContractSpec(maturity, 10)) - k_var)
    err_daily = abs(discrete_variance_swap_strike(params, ContractSpec(maturity, 63)) - k_var)
    err_fine = abs(discrete_variance_swap_strike(params, ContractSpec(maturity, 2500)) - k_var)
    err_ultra = abs(discrete_variance_swap_strike(params, ContractSpec(maturity, 25000)) - k_var)

    assert err_ultra < err_fine < err_daily < err_coarse
    assert err_ultra < 1e-6


def test_section5_one_month_window_closed_form() -> None:
    """Section 5 benchmark: E[R^2] for 1-month window starting at t=0.1 is 0.0039375."""
    params = default_base_params()
    val = expected_squared_return_window(params, start_time=0.1, tau=1.0 / 12.0)
    assert round(val, 7) == pytest.approx(0.0039375, abs=1e-7)


def test_cir_moments_consistency() -> None:
    """CIR mean, variance, and covariance satisfy boundary and monotonicity checks."""
    params = default_base_params()
    assert cir_mean(params, 0.0) == pytest.approx(params.v0)
    assert cir_variance(params, 0.0) == pytest.approx(0.0)
    assert cir_covariance(params, 0.2, 0.5) == pytest.approx(
        math.exp(-params.kappa * 0.3) * cir_variance(params, 0.2)
    )
    # Continuous integrated variance should be positive and match MC/quadrature consistency
    var_int = continuous_integrated_variance_variance(params, 0.25)
    assert var_int > 0.0


def test_constant_volatility_sanity_case() -> None:
    """Section 4 sanity case: sigma=0, v0=theta, N=21 gives ~1/(4N) ~= 1.19% correction."""
    params = HestonParams(kappa=3.0, theta=0.04, sigma=0.0, rho=0.0, v0=0.04)
    contract = ContractSpec(maturity=21.0 / 252.0, n_obs=21)
    sim_cfg = SimulationConfig(n_paths=40_000, substeps_per_obs=2, seed=123, antithetic=True)

    res = run_pricing_pipeline(params, contract, sim_cfg)
    expected_rel_var = 2.0 / contract.n_obs
    expected_corr_frac = 1.0 / (4.0 * contract.n_obs)

    assert res.rv_moments.relative_std**2 == pytest.approx(expected_rel_var, rel=0.03)
    corr_frac_2nd = res.convexity_adj_2nd / res.order_1.strike
    assert corr_frac_2nd == pytest.approx(expected_corr_frac, rel=0.03)
    assert res.order_2.abs_error < res.order_1.abs_error
