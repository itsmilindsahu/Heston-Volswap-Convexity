"""Heston discretely sampled volatility swap convexity correction study."""

from .cir import (
    cir_covariance,
    cir_mean,
    cir_variance,
    continuous_integrated_variance_variance,
    continuous_variance_swap_strike,
)
from .closed_form import (
    WindowCoefficients,
    discrete_variance_swap_strike,
    expected_squared_return_window,
    solve_a2_c2_ode,
    window_coefficients,
)
from .params import (
    ContractSpec,
    HestonParams,
    SimulationConfig,
    default_base_contract,
    default_base_params,
)
from .pricing import (
    CIRValidationSummary,
    RealisedVarianceMoments,
    TaylorApproximationResult,
    VolatilitySwapAnalysis,
    analyze_volatility_swap,
    gamma_approximation,
    lognormal_approximation,
    run_pricing_pipeline,
)
from .simulator import (
    SimulationOutput,
    WindowMomentEstimate,
    simulate_realised_variance,
    simulate_window_r2,
)

__all__ = [
    "CIRValidationSummary",
    "ContractSpec",
    "HestonParams",
    "gamma_approximation",
    "lognormal_approximation",
    "RealisedVarianceMoments",
    "SimulationConfig",
    "SimulationOutput",
    "TaylorApproximationResult",
    "VolatilitySwapAnalysis",
    "WindowCoefficients",
    "WindowMomentEstimate",
    "analyze_volatility_swap",
    "cir_covariance",
    "cir_mean",
    "cir_variance",
    "continuous_integrated_variance_variance",
    "continuous_variance_swap_strike",
    "default_base_contract",
    "default_base_params",
    "discrete_variance_swap_strike",
    "expected_squared_return_window",
    "run_pricing_pipeline",
    "simulate_realised_variance",
    "simulate_window_r2",
    "solve_a2_c2_ode",
    "window_coefficients",
]
