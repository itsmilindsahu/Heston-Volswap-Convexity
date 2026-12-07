"""Heston full-truncation Euler Monte Carlo simulation engine."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .params import ContractSpec, HestonParams, SimulationConfig


@dataclass
class SimulationOutput:
    """Outputs and diagnostics from a Heston Monte Carlo simulation."""

    rv_d: np.ndarray
    obs_times: np.ndarray
    variance_mean_by_obs: np.ndarray
    variance_var_by_obs: np.ndarray
    variance_se_by_obs: np.ndarray
    dt: float
    runtime_seconds: float


@dataclass(frozen=True)
class WindowMomentEstimate:
    """Monte Carlo estimate of E[R^2] for a single forward window [t_start, t_start + tau]."""

    mean_r2: float
    std_err: float
    n_paths: int
    dt: float
    runtime_seconds: float


def _euler_substep_chunk(
    v: np.ndarray,
    dx_accum: np.ndarray,
    rng: np.random.Generator,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    dt: float,
    substeps: int,
    antithetic: bool,
) -> None:
    """Advance (v, dx_accum) in-place across `substeps` Euler steps of size `dt`."""
    sqrt_dt = math.sqrt(dt)
    sqrt_one_minus_rho2 = math.sqrt(max(0.0, 1.0 - rho * rho))
    n = v.shape[0]
    half = n // 2 if antithetic else n

    for _ in range(substeps):
        v_pos = np.maximum(v, 0.0)
        sqrt_v = np.sqrt(v_pos)

        z2_half = rng.standard_normal(half)
        z_perp_half = rng.standard_normal(half)
        if antithetic:
            z2 = np.concatenate((z2_half, -z2_half))
            z_perp = np.concatenate((z_perp_half, -z_perp_half))
        else:
            z2 = z2_half
            z_perp = z_perp_half

        z1 = rho * z2 + sqrt_one_minus_rho2 * z_perp

        dx_accum += -0.5 * v_pos * dt + sqrt_v * sqrt_dt * z1
        v += kappa * (theta - v_pos) * dt + sigma * sqrt_v * sqrt_dt * z2


def simulate_realised_variance(
    params: HestonParams,
    contract: ContractSpec,
    sim_config: SimulationConfig,
) -> SimulationOutput:
    """Simulate Heston paths using full-truncation Euler and compute discrete RV_d.

    Memory-efficient chunked simulation: only stores per-path RV_d and streaming
    observation-time variance moments (mean, variance) across all paths.
    """
    t0 = time.perf_counter()

    n_paths = sim_config.n_paths
    n_obs = contract.n_obs
    delta = contract.delta
    substeps = sim_config.substeps_per_obs
    dt = delta / substeps

    rv_d = np.empty(n_paths, dtype=np.float64)
    obs_times = np.linspace(0.0, contract.maturity, n_obs + 1, dtype=np.float64)

    # Streaming sums for exact sample mean and variance at each observation date
    sum_v = np.zeros(n_obs + 1, dtype=np.float64)
    sum_v2 = np.zeros(n_obs + 1, dtype=np.float64)

    chunk_size = sim_config.chunk_size
    if sim_config.antithetic and chunk_size % 2 != 0:
        chunk_size += 1

    ss = np.random.SeedSequence(sim_config.seed)
    n_chunks = math.ceil(n_paths / chunk_size)
    child_seeds = ss.spawn(n_chunks)

    offset = 0
    for chunk_idx in range(n_chunks):
        cur_n = min(chunk_size, n_paths - offset)
        rng = np.random.default_rng(child_seeds[chunk_idx])

        v = np.full(cur_n, params.v0, dtype=np.float64)
        rv_sum = np.zeros(cur_n, dtype=np.float64)

        sum_v[0] += float(np.sum(v))
        sum_v2[0] += float(np.sum(v * v))

        for obs_idx in range(1, n_obs + 1):
            r_i = np.zeros(cur_n, dtype=np.float64)
            _euler_substep_chunk(
                v=v,
                dx_accum=r_i,
                rng=rng,
                kappa=params.kappa,
                theta=params.theta,
                sigma=params.sigma,
                rho=params.rho,
                dt=dt,
                substeps=substeps,
                antithetic=sim_config.antithetic,
            )
            rv_sum += r_i * r_i
            sum_v[obs_idx] += float(np.sum(v))
            sum_v2[obs_idx] += float(np.sum(v * v))

        rv_d[offset : offset + cur_n] = rv_sum / contract.maturity
        offset += cur_n

    variance_mean = sum_v / n_paths
    # Unbiased sample variance using E[v^2] - (E[v])^2 scaled by n / (n - 1)
    raw_var = np.maximum(0.0, (sum_v2 / n_paths) - (variance_mean * variance_mean))
    if n_paths > 1:
        variance_var = raw_var * (n_paths / (n_paths - 1))
        variance_se = np.sqrt(variance_var / n_paths)
    else:
        variance_var = raw_var
        variance_se = np.zeros_like(raw_var)

    runtime = time.perf_counter() - t0
    return SimulationOutput(
        rv_d=rv_d,
        obs_times=obs_times,
        variance_mean_by_obs=variance_mean,
        variance_var_by_obs=variance_var,
        variance_se_by_obs=variance_se,
        dt=dt,
        runtime_seconds=runtime,
    )


def simulate_window_r2(
    params: HestonParams,
    start_time: float,
    tau: float,
    n_paths: int = 300_000,
    dt: float = 1.0 / 2520.0,
    seed: int = 42,
    chunk_size: int = 50_000,
) -> WindowMomentEstimate:
    """Simulate E[R^2] over [start_time, start_time + tau] with full-truncation Euler."""
    if start_time < 0.0 or tau <= 0.0:
        raise ValueError("start_time must be >= 0 and tau must be > 0")

    t0 = time.perf_counter()

    steps_before = round(start_time / dt) if start_time > 0.0 else 0
    dt_before = (start_time / steps_before) if steps_before > 0 else dt

    steps_win = max(1, round(tau / dt))
    dt_win = tau / steps_win

    ss = np.random.SeedSequence(seed)
    n_chunks = math.ceil(n_paths / chunk_size)
    child_seeds = ss.spawn(n_chunks)

    r2_all = np.empty(n_paths, dtype=np.float64)
    offset = 0
    for chunk_idx in range(n_chunks):
        cur_n = min(chunk_size, n_paths - offset)
        rng = np.random.default_rng(child_seeds[chunk_idx])

        v = np.full(cur_n, params.v0, dtype=np.float64)
        if steps_before > 0:
            dummy_dx = np.zeros(cur_n, dtype=np.float64)
            _euler_substep_chunk(
                v=v,
                dx_accum=dummy_dx,
                rng=rng,
                kappa=params.kappa,
                theta=params.theta,
                sigma=params.sigma,
                rho=params.rho,
                dt=dt_before,
                substeps=steps_before,
                antithetic=False,
            )

        r_win = np.zeros(cur_n, dtype=np.float64)
        _euler_substep_chunk(
            v=v,
            dx_accum=r_win,
            rng=rng,
            kappa=params.kappa,
            theta=params.theta,
            sigma=params.sigma,
            rho=params.rho,
            dt=dt_win,
            substeps=steps_win,
            antithetic=False,
        )
        r2_all[offset : offset + cur_n] = r_win * r_win
        offset += cur_n

    mean_r2 = float(np.mean(r2_all))
    std_err = float(np.std(r2_all, ddof=1) / math.sqrt(n_paths))
    runtime = time.perf_counter() - t0
    return WindowMomentEstimate(
        mean_r2=mean_r2,
        std_err=std_err,
        n_paths=n_paths,
        dt=dt_win,
        runtime_seconds=runtime,
    )
