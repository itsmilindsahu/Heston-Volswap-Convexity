"""Closed-form CIR variance process moments and continuous variance swap formulas."""

from __future__ import annotations

import math
from typing import Union

import numpy as np
from scipy import integrate

from .params import HestonParams

ArrayLike = Union[float, np.ndarray]


def cir_mean(params: HestonParams, t: ArrayLike) -> ArrayLike:
    """Closed-form E[v_t] for the CIR variance process (Eq. 3).

    E[v_t] = theta + (v0 - theta) * exp(-kappa * t)
    """
    t_arr = np.asarray(t, dtype=np.float64)
    res = params.theta + (params.v0 - params.theta) * np.exp(-params.kappa * t_arr)
    return float(res) if np.ndim(t) == 0 else res


def cir_variance(params: HestonParams, t: ArrayLike) -> ArrayLike:
    """Closed-form Var[v_t] for the CIR variance process (Eq. 4).

    Var[v_t] = v0 * (sigma^2 / kappa) * (e^{-kappa t} - e^{-2 kappa t})
             + theta * (sigma^2 / (2 kappa)) * (1 - e^{-kappa t})^2
    """
    t_arr = np.asarray(t, dtype=np.float64)
    exp_kt = np.exp(-params.kappa * t_arr)
    one_minus_exp = -np.expm1(-params.kappa * t_arr)
    sig2_over_k = (params.sigma ** 2) / params.kappa
    term1 = params.v0 * sig2_over_k * exp_kt * one_minus_exp
    term2 = params.theta * 0.5 * sig2_over_k * (one_minus_exp ** 2)
    res = term1 + term2
    return float(res) if np.ndim(t) == 0 else res


def cir_covariance(params: HestonParams, s: float, t: float) -> float:
    """Closed-form Cov(v_s, v_t) = exp(-kappa * |t - s|) * Var[v_{min(s, t)}] (Eq. 4)."""
    if s < 0.0 or t < 0.0:
        raise ValueError("s and t must be non-negative")
    t_min = min(s, t)
    t_max = max(s, t)
    var_min = float(cir_variance(params, t_min))
    return math.exp(-params.kappa * (t_max - t_min)) * var_min


def continuous_variance_swap_strike(params: HestonParams, maturity: float) -> float:
    """Continuous-sampling fair variance swap strike K_var(T) (Eq. 5).

    K_var(T) = theta + (v0 - theta) * (1 - exp(-kappa * T)) / (kappa * T)
    """
    if maturity <= 0.0:
        raise ValueError(f"maturity must be positive, got {maturity}")
    z = params.kappa * maturity
    if abs(z) < 1e-8:
        factor = 1.0 - 0.5 * z + (z ** 2) / 6.0 - (z ** 3) / 24.0
    else:
        factor = -math.expm1(-z) / z
    return params.theta + (params.v0 - params.theta) * factor


def continuous_integrated_variance_variance(params: HestonParams, maturity: float) -> float:
    """Continuous-sampling benchmark Var(int_0^T v_t dt) via 2D numerical quadrature (Section 4).

    Var(int_0^T v_t dt) = 2 * int_0^T int_0^t exp(-kappa * (t - s)) * Var[v_s] ds dt
    """
    if maturity <= 0.0:
        raise ValueError(f"maturity must be positive, got {maturity}")

    def integrand(s: float, t: float) -> float:
        return math.exp(-params.kappa * (t - s)) * float(cir_variance(params, s))

    val, _ = integrate.dblquad(
        integrand,
        0.0,
        maturity,
        lambda _t: 0.0,
        lambda t: t,
        epsabs=1e-12,
        epsrel=1e-10,
    )
    return 2.0 * val
