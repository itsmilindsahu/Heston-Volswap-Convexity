"""Closed-form discretely sampled variance swap formulas (Section 3 of study plan)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import integrate

from .cir import cir_mean, cir_variance
from .params import ContractSpec, HestonParams


@dataclass(frozen=True)
class WindowCoefficients:
    """Riccati expansion coefficients for a single return window of length tau."""

    tau: float
    b_tau: float
    c1: float
    d1: float
    a2: float
    c2: float


def _b_tau(kappa: float, tau: float) -> float:
    z = kappa * tau
    if abs(z) < 1e-5:
        return tau * (1.0 - z / 2.0 + z**2 / 6.0 - z**3 / 24.0 + z**4 / 120.0)
    return -math.expm1(-z) / kappa


def window_coefficients(params: HestonParams, tau: float) -> WindowCoefficients:
    """Compute first- and second-order Riccati expansion coefficients for window length tau.

    Implements Eq. (9)-(11) from Section 3 with cancellation-safe branches for small kappa*tau.
    """
    if tau < 0.0:
        raise ValueError(f"tau must be non-negative, got {tau}")
    if tau == 0.0:
        return WindowCoefficients(tau=0.0, b_tau=0.0, c1=0.0, d1=0.0, a2=0.0, c2=0.0)

    k = params.kappa
    theta = params.theta
    sig = params.sigma
    rho = params.rho
    z = k * tau

    b = _b_tau(k, tau)
    e_neg = math.exp(-z)

    # First-order pieces: E[R | v_s] = c1 + d1 * v_s
    if abs(z) < 1e-4:
        tau_minus_b = (z**2 / 2.0 - z**3 / 6.0 + z**4 / 24.0 - z**5 / 120.0 + z**6 / 720.0) / k
    else:
        tau_minus_b = tau - b
    c1 = -0.5 * theta * tau_minus_b
    d1 = -0.5 * b

    # Second-order a2(tau) (Eq. 10)
    if abs(z) < 1e-3:
        x_val = tau * (1.0 + z / 2.0 + z**2 / 6.0 + z**3 / 24.0 + z**4 / 120.0 + z**5 / 720.0)
        x_minus_tau = (z**2 / 2.0 + z**3 / 6.0 + z**4 / 24.0 + z**5 / 120.0 + z**6 / 720.0) / k
        x_minus_2tau_plus_b = 2.0 * (z**3 / 6.0 + z**5 / 120.0 + z**7 / 5040.0) / k
    else:
        x_val = math.expm1(z) / k
        x_minus_tau = x_val - tau
        x_minus_2tau_plus_b = 2.0 * (math.sinh(z) - z) / k

    a2 = e_neg * (
        -0.5 * x_val
        + (rho * sig / (2.0 * k)) * x_minus_tau
        - (sig**2 / (8.0 * k**2)) * x_minus_2tau_plus_b
    )

    # Second-order C2(tau) (Eq. 11)
    if abs(z) < 2e-2:
        # Cancellation-safe series for ((tau - B)/k - S1) and ((tau - B)/k - 2*S1 + (1-E)^2/(2 k^2))
        term_rho = (
            z**3 / 6.0 - z**4 / 12.0 + z**5 / 40.0 - z**6 / 180.0 + z**7 / 1008.0
        ) / (k**2)
        term_sig2 = (
            z**4 / 12.0 - z**5 / 15.0 + 11.0 * z**6 / 360.0 - 13.0 * z**7 / 1260.0
        ) / (k**2)
    else:
        s1 = (1.0 - e_neg * (1.0 + z)) / (k**2)
        tau_b_over_k = tau_minus_b / k
        term_rho = tau_b_over_k - s1
        term_sig2 = tau_b_over_k - 2.0 * s1 + ((-math.expm1(-z)) ** 2) / (2.0 * k**2)

    c2 = k * theta * (
        -tau_minus_b / (2.0 * k)
        + (rho * sig / (2.0 * k)) * term_rho
        - (sig**2 / (8.0 * k**2)) * term_sig2
    )

    return WindowCoefficients(tau=tau, b_tau=b, c1=c1, d1=d1, a2=a2, c2=c2)


def solve_a2_c2_ode(params: HestonParams, tau: float) -> tuple[float, float]:
    """Direct numerical ODE integration of Eq. (9) for verification of a2(tau) and C2(tau)."""
    if tau == 0.0:
        return 0.0, 0.0

    def rhs(s: float, y: np.ndarray) -> list[float]:
        b_s = _b_tau(params.kappa, s)
        da2 = (
            -params.kappa * y[0]
            - (params.sigma**2 / 8.0) * (b_s**2)
            + 0.5 * params.rho * params.sigma * b_s
            - 0.5
        )
        dc2 = params.kappa * params.theta * y[0]
        return [da2, dc2]

    sol = integrate.solve_ivp(
        rhs,
        (0.0, tau),
        [0.0, 0.0],
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solve failed: {sol.message}")
    return float(sol.y[0, -1]), float(sol.y[1, -1])


def expected_squared_return_window(
    params: HestonParams,
    start_time: float,
    tau: float,
    coeffs: WindowCoefficients | None = None,
) -> float:
    """Closed-form E[R^2] for a return window [start_time, start_time + tau] (Eq. 12)."""
    if start_time < 0.0:
        raise ValueError(f"start_time must be non-negative, got {start_time}")
    if coeffs is None:
        coeffs = window_coefficients(params, tau)
    m = float(cir_mean(params, start_time))
    v = float(cir_variance(params, start_time))
    return (
        -2.0 * coeffs.c2
        - 2.0 * coeffs.a2 * m
        + coeffs.c1**2
        + 2.0 * coeffs.c1 * coeffs.d1 * m
        + (coeffs.d1**2) * (v + m**2)
    )


def discrete_variance_swap_strike(params: HestonParams, contract: ContractSpec) -> float:
    """Exact closed-form discretely sampled variance swap strike K_d (Eq. 6 & Eq. 12).

    K_d = E[RV_d] = (A / N) * sum_{i=1}^N E[R_i^2], where t_{i-1} = (i - 1) * Delta.
    """
    tau = contract.delta
    coeffs = window_coefficients(params, tau)
    start_times = np.arange(contract.n_obs, dtype=np.float64) * tau
    m = np.asarray(cir_mean(params, start_times), dtype=np.float64)
    v = np.asarray(cir_variance(params, start_times), dtype=np.float64)
    e_r2 = (
        -2.0 * coeffs.c2
        - 2.0 * coeffs.a2 * m
        + coeffs.c1**2
        + 2.0 * coeffs.c1 * coeffs.d1 * m
        + (coeffs.d1**2) * (v + m**2)
    )
    return float(contract.annualisation_factor * np.mean(e_r2))
