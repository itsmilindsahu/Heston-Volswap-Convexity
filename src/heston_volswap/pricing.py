"""Volatility swap pricing: MC benchmark, Taylor convexity corrections, and error metrics."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from .cir import cir_mean, cir_variance, continuous_variance_swap_strike
from .closed_form import discrete_variance_swap_strike
from .params import ContractSpec, HestonParams, SimulationConfig
from .simulator import SimulationOutput, simulate_realised_variance


@dataclass(frozen=True)
class RealisedVarianceMoments:
    """Distribution moments of discretely sampled realised variance RV_d."""

    mc_mean: float
    mc_mean_se: float
    analytic_kd: float
    continuous_kvar: float
    variance: float
    std_dev: float
    relative_std: float
    third_central_moment: float
    skewness: float
    fourth_central_moment: float
    excess_kurtosis: float


@dataclass(frozen=True)
class TaylorApproximationResult:
    """Pricing and error metrics for 1st, 2nd, and 3rd order Taylor approximations."""

    order: int
    strike: float
    signed_error: float  # approx - mc_benchmark
    abs_error: float
    rel_error: float  # abs_error / mc_benchmark
    paired_diff_mean: float  # mean(sqrt(RV_d) - T_k(RV_d))
    paired_diff_se: float
    paired_diff_ci95: tuple[float, float]
    resolved_at_95pct: bool  # True when |paired_diff_mean| > 1.96 * paired_diff_se


@dataclass(frozen=True)
class CIRValidationSummary:
    """Validation of simulated variance moments against closed-form CIR moments."""

    max_abs_mean_err: float
    max_rel_mean_err: float
    max_abs_var_err: float
    max_rel_var_err: float
    final_time: float
    final_mc_mean: float
    final_cir_mean: float
    final_mc_var: float
    final_cir_var: float


@dataclass(frozen=True)
class VolatilitySwapAnalysis:
    """Complete analysis comparing Exact MC (Pricing A) vs Taylor approximations (Pricing B)."""

    params: HestonParams
    contract: ContractSpec
    n_paths: int
    dt: float
    mc_vol_strike: float
    mc_vol_se: float
    mc_vol_ci95: tuple[float, float]
    rv_moments: RealisedVarianceMoments
    order_1: TaylorApproximationResult
    order_2: TaylorApproximationResult
    order_3: TaylorApproximationResult
    convexity_adj_mc: float  # sqrt(K_d) - K_vol_MC
    convexity_adj_2nd: float  # sqrt(K_d) - K_vol^(2)
    convexity_adj_3rd: float  # sqrt(K_d) - K_vol^(3)
    third_to_second_ratio: float
    validity_status: str
    cir_validation: CIRValidationSummary
    sim_runtime_seconds: float
    taylor_runtime_seconds: float


def lognormal_approximation(m: float, v: float) -> float:
    """Lognormal moment approximation for E[sqrt(RV)]."""
    if m <= 0.0:
        raise ValueError("m must be positive")
    x = v / (m * m)
    return math.sqrt(m) * (1.0 + x) ** (-0.125)


def gamma_approximation(m: float, v: float) -> float:
    """Gamma moment approximation for E[sqrt(RV)], using gammaln for stability."""
    if m <= 0.0:
        raise ValueError("m must be positive")
    if v <= 0.0:
        return math.sqrt(m)
    x = v / (m * m)
    a = 1.0 / x
    log_ratio = (
        gammaln(a + 0.5)
        - gammaln(a)
        - 0.5 * math.log(a)
    )
    return math.sqrt(m) * math.exp(float(log_ratio))


def compute_rv_moments(
    rv_d: np.ndarray,
    analytic_kd: float,
    continuous_kvar: float,
) -> RealisedVarianceMoments:
    """Compute sample and analytic-centered moments of simulated RV_d."""
    n = rv_d.shape[0]
    mc_mean = float(np.mean(rv_d))
    sample_var = float(np.var(rv_d, ddof=1)) if n > 1 else 0.0
    mc_mean_se = math.sqrt(sample_var / n) if n > 0 else 0.0

    # Central moments around analytic K_d (Section 4)
    diff_kd = rv_d - analytic_kd
    m2_kd = float(np.mean(diff_kd**2))
    m3_kd = float(np.mean(diff_kd**3))
    m4_kd = float(np.mean(diff_kd**4))

    std_dev = math.sqrt(m2_kd)
    rel_std = std_dev / analytic_kd if analytic_kd > 0.0 else float("inf")
    skewness = m3_kd / (std_dev**3) if std_dev > 0.0 else 0.0
    excess_kurtosis = (m4_kd / (m2_kd**2) - 3.0) if m2_kd > 0.0 else 0.0

    return RealisedVarianceMoments(
        mc_mean=mc_mean,
        mc_mean_se=mc_mean_se,
        analytic_kd=analytic_kd,
        continuous_kvar=continuous_kvar,
        variance=m2_kd,
        std_dev=std_dev,
        relative_std=rel_std,
        third_central_moment=m3_kd,
        skewness=skewness,
        fourth_central_moment=m4_kd,
        excess_kurtosis=excess_kurtosis,
    )


def _taylor_result(
    order: int,
    approx_strike: float,
    mc_strike: float,
    sqrt_rv: np.ndarray,
    per_path_taylor: np.ndarray,
) -> TaylorApproximationResult:
    diff_path = sqrt_rv - per_path_taylor
    n = diff_path.shape[0]
    paired_mean = float(np.mean(diff_path))
    paired_se = float(np.std(diff_path, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    margin = 1.959963984540054 * paired_se
    ci = (paired_mean - margin, paired_mean + margin)

    # Signed truncation error; paired_diff_mean already removes MC mean-RV noise.
    signed_err = -paired_mean
    abs_err = abs(signed_err)
    rel_err = abs_err / mc_strike if mc_strike > 0.0 else float("inf")
    resolved = abs(paired_mean) > margin

    return TaylorApproximationResult(
        order=order,
        strike=approx_strike,
        signed_error=signed_err,
        abs_error=abs_err,
        rel_error=rel_err,
        paired_diff_mean=paired_mean,
        paired_diff_se=paired_se,
        paired_diff_ci95=ci,
        resolved_at_95pct=resolved,
    )


def _validate_cir_moments(params: HestonParams, sim_out: SimulationOutput) -> CIRValidationSummary:
    times = sim_out.obs_times
    theo_mean = np.asarray(cir_mean(params, times), dtype=np.float64)
    theo_var = np.asarray(cir_variance(params, times), dtype=np.float64)

    mean_err = np.abs(sim_out.variance_mean_by_obs - theo_mean)
    var_err = np.abs(sim_out.variance_var_by_obs - theo_var)

    rel_mean_err = mean_err / np.maximum(theo_mean, 1e-15)
    # Exclude t=0 where theo_var == 0
    if len(times) > 1:
        rel_var_err = var_err[1:] / np.maximum(theo_var[1:], 1e-15)
        max_rel_var_err = float(np.max(rel_var_err))
    else:
        max_rel_var_err = 0.0

    return CIRValidationSummary(
        max_abs_mean_err=float(np.max(mean_err)),
        max_rel_mean_err=float(np.max(rel_mean_err)),
        max_abs_var_err=float(np.max(var_err)),
        max_rel_var_err=max_rel_var_err,
        final_time=float(times[-1]),
        final_mc_mean=float(sim_out.variance_mean_by_obs[-1]),
        final_cir_mean=float(theo_mean[-1]),
        final_mc_var=float(sim_out.variance_var_by_obs[-1]),
        final_cir_var=float(theo_var[-1]),
    )


def classify_validity(relative_std: float, third_to_second_ratio: float) -> str:
    """Classify Taylor approximation regime per Section 4 validity criterion."""
    if relative_std < 0.3 and third_to_second_ratio < 0.2:
        return "valid_2nd_order"
    if relative_std < 0.5 and third_to_second_ratio < 0.5:
        return "needs_3rd_order"
    return "unreliable"


def analyze_volatility_swap(
    params: HestonParams,
    contract: ContractSpec,
    sim_out: SimulationOutput,
) -> VolatilitySwapAnalysis:
    """Evaluate MC benchmark and 1st/2nd/3rd-order Taylor convexity corrections on simulated paths."""
    t_taylor_start = time.perf_counter()

    rv_d = sim_out.rv_d
    n_paths = rv_d.shape[0]
    sqrt_rv = np.sqrt(rv_d)

    # Pricing A: Exact Monte Carlo benchmark
    mc_vol_strike = float(np.mean(sqrt_rv))
    mc_vol_se = float(np.std(sqrt_rv, ddof=1) / math.sqrt(n_paths)) if n_paths > 1 else 0.0
    margin = 1.959963984540054 * mc_vol_se
    mc_ci95 = (mc_vol_strike - margin, mc_vol_strike + margin)

    # Closed-form variance swap strikes
    k_d = discrete_variance_swap_strike(params, contract)
    k_var = continuous_variance_swap_strike(params, contract.maturity)

    moments = compute_rv_moments(rv_d, analytic_kd=k_d, continuous_kvar=k_var)

    # Pricing B: Taylor expansions around mu = K_d (Eq. 13 & 14)
    sqrt_kd = math.sqrt(k_d)
    diff = rv_d - k_d

    # Per-path Taylor series (Eq. 13) for paired error evaluation
    t1_path = np.full(n_paths, sqrt_kd, dtype=np.float64)
    t2_path = t1_path + diff / (2.0 * sqrt_kd) - (diff**2) / (8.0 * (k_d**1.5))
    t3_path = t2_path + (diff**3) / (16.0 * (k_d**2.5))

    # Expectation-based strikes (Eq. 14)
    term_2 = -moments.variance / (8.0 * (k_d**2))
    term_3 = moments.third_central_moment / (16.0 * (k_d**3))

    k_vol_1 = sqrt_kd
    k_vol_2 = sqrt_kd * (1.0 + term_2)
    k_vol_3 = sqrt_kd * (1.0 + term_2 + term_3)

    order_1 = _taylor_result(1, k_vol_1, mc_vol_strike, sqrt_rv, t1_path)
    order_2 = _taylor_result(2, k_vol_2, mc_vol_strike, sqrt_rv, t2_path)
    order_3 = _taylor_result(3, k_vol_3, mc_vol_strike, sqrt_rv, t3_path)

    third_to_second_ratio = abs(term_3) / abs(term_2) if abs(term_2) > 0.0 else 0.0
    validity_status = classify_validity(moments.relative_std, third_to_second_ratio)

    taylor_runtime = time.perf_counter() - t_taylor_start
    cir_val = _validate_cir_moments(params, sim_out)

    return VolatilitySwapAnalysis(
        params=params,
        contract=contract,
        n_paths=n_paths,
        dt=sim_out.dt,
        mc_vol_strike=mc_vol_strike,
        mc_vol_se=mc_vol_se,
        mc_vol_ci95=mc_ci95,
        rv_moments=moments,
        order_1=order_1,
        order_2=order_2,
        order_3=order_3,
        convexity_adj_mc=sqrt_kd - mc_vol_strike,
        convexity_adj_2nd=sqrt_kd - k_vol_2,
        convexity_adj_3rd=sqrt_kd - k_vol_3,
        third_to_second_ratio=third_to_second_ratio,
        validity_status=validity_status,
        cir_validation=cir_val,
        sim_runtime_seconds=sim_out.runtime_seconds,
        taylor_runtime_seconds=taylor_runtime,
    )


def run_pricing_pipeline(
    params: HestonParams,
    contract: ContractSpec,
    sim_config: SimulationConfig,
) -> VolatilitySwapAnalysis:
    """End-to-end simulation + volatility swap pricing + validation pipeline."""
    sim_out = simulate_realised_variance(params, contract, sim_config)
    return analyze_volatility_swap(params, contract, sim_out)
