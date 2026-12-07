"""Parameter and configuration dataclasses for Heston volatility swap studies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SamplingConvention = Literal["daily", "weekly", "monthly"]

TRADING_DAYS_PER_YEAR = 252
WEEKS_PER_YEAR = 52
MONTHS_PER_YEAR = 12


@dataclass(frozen=True)
class HestonParams:
    """Risk-neutral Heston stochastic volatility parameters (zero rates & dividends).

    SDEs:
        dS_t = S_t * sqrt(v_t) * dW1_t
        dv_t = kappa * (theta - v_t) * dt + sigma * sqrt(v_t) * dW2_t
        d<W1, W2>_t = rho * dt
    """

    kappa: float
    theta: float
    sigma: float
    rho: float
    v0: float

    def __post_init__(self) -> None:
        if self.kappa <= 0.0:
            raise ValueError(f"kappa must be positive, got {self.kappa}")
        if self.theta <= 0.0:
            raise ValueError(f"theta must be positive, got {self.theta}")
        if self.sigma < 0.0:
            raise ValueError(f"sigma must be non-negative, got {self.sigma}")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must be in [-1, 1], got {self.rho}")
        if self.v0 < 0.0:
            raise ValueError(f"v0 must be non-negative, got {self.v0}")

    @property
    def feller_lhs(self) -> float:
        """2 * kappa * theta."""
        return 2.0 * self.kappa * self.theta

    @property
    def feller_rhs(self) -> float:
        """sigma^2."""
        return self.sigma * self.sigma

    @property
    def is_feller_satisfied(self) -> bool:
        """True when 2 * kappa * theta >= sigma^2."""
        return self.feller_lhs >= self.feller_rhs

    @property
    def feller_ratio(self) -> float:
        """Ratio 2 * kappa * theta / sigma^2 (>= 1 satisfies Feller)."""
        if self.sigma == 0.0:
            return float("inf")
        return self.feller_lhs / self.feller_rhs


@dataclass(frozen=True)
class ContractSpec:
    """Discrete volatility/variance swap contract specification.

    Convention (fixed for the study):
        - Zero rates and dividends.
        - Raw (non-demeaned) log returns R_i = ln(S_{t_i} / S_{t_{i-1}}).
        - Divide by N (not N - 1).
        - RV_d = (A / N) * sum_{i=1}^N R_i^2 = (1 / T) * sum_{i=1}^N R_i^2,
          where A = 1 / Delta = N / T.
    """

    maturity: float
    n_obs: int

    def __post_init__(self) -> None:
        if self.maturity <= 0.0:
            raise ValueError(f"maturity must be positive, got {self.maturity}")
        if self.n_obs <= 0:
            raise ValueError(f"n_obs must be positive, got {self.n_obs}")

    @property
    def delta(self) -> float:
        """Observation step Delta = T / N."""
        return self.maturity / self.n_obs

    @property
    def annualisation_factor(self) -> float:
        """Annualisation factor A = 1 / Delta = N / T."""
        return self.n_obs / self.maturity

    @classmethod
    def from_annualisation(cls, maturity: float, annualisation: int = TRADING_DAYS_PER_YEAR) -> ContractSpec:
        """Build a contract spec from maturity T (years) and annualisation factor A."""
        n_obs = round(maturity * annualisation)
        if n_obs <= 0:
            raise ValueError(f"maturity * annualisation must round to >= 1, got {maturity * annualisation}")
        actual_maturity = n_obs / annualisation
        return cls(maturity=actual_maturity, n_obs=n_obs)


@dataclass(frozen=True)
class SimulationConfig:
    """Monte Carlo simulation settings for full-truncation Euler."""

    n_paths: int = 300_000
    substeps_per_obs: int = 10
    seed: int = 42
    chunk_size: int = 50_000
    antithetic: bool = False

    def __post_init__(self) -> None:
        if self.n_paths <= 0:
            raise ValueError(f"n_paths must be positive, got {self.n_paths}")
        if self.substeps_per_obs <= 0:
            raise ValueError(f"substeps_per_obs must be positive, got {self.substeps_per_obs}")
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.antithetic and self.n_paths % 2 != 0:
            raise ValueError("n_paths must be even when antithetic=True")


def default_base_params() -> HestonParams:
    """Base parameter set from Sections 5 & 6 of the study plan."""
    return HestonParams(kappa=3.0, theta=0.04, sigma=0.5, rho=-0.7, v0=0.05)


def default_base_contract() -> ContractSpec:
    """Base contract: T = 0.25 years (3 months) with daily sampling (N = 63, A = 252)."""
    return ContractSpec.from_annualisation(maturity=0.25, annualisation=TRADING_DAYS_PER_YEAR)
