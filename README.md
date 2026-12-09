# Heston Volatility Swap Convexity Study

A standalone Python framework for studying the accuracy and failure boundaries of Taylor-series convexity corrections for discretely sampled volatility swaps under the Heston stochastic volatility model.

## Contract Convention

- Zero interest rates and dividends ($r = q = 0$).
- Non-demeaned log returns $R_i = \ln(S_{t_i} / S_{t_{i-1}})$ at $N$ evenly spaced observations $t_i = i\Delta$ ($T = N\Delta$, annualisation factor $A = 1/\Delta$).
- Divide-by-$N$ discrete realised variance:
  $$RV_d = \frac{1}{T}\sum_{i=1}^N R_i^2 = \frac{A}{N}\sum_{i=1}^N R_i^2$$

## Project Structure

- `src/heston_volswap/params.py`: `HestonParams`, `ContractSpec`, `SimulationConfig`, and base presets.
- `src/heston_volswap/cir.py`: Closed-form CIR variance mean, variance, covariance, continuous variance swap $K_{\text{var}}(T)$, and numerical $\text{Var}(\int_0^T v_t\,dt)$.
- `src/heston_volswap/closed_form.py`: Exact discrete variance swap strike $K_d$, window $\mathbb{E}[R_i^2]$, Riccati coefficients $(a_2, C_2)$, and direct ODE solver verification.
- `src/heston_volswap/simulator.py`: Chunked Heston full-truncation Euler Monte Carlo simulator.
- `src/heston_volswap/pricing.py`: Exact MC volatility swap benchmark (Pricing A), 1st/2nd/3rd-order Taylor expansions around $K_d$ (Pricing B), paired standard errors, CIR validation, and validity criteria.
- `src/heston_volswap/experiments.py`: Experiments 1–6 ($\sigma$, $T$, $\kappa$, $\rho$, sampling frequency, and $\sigma \times T \times \kappa$ grid), path-count convergence study, and Euler time-step sensitivity study.
- `src/heston_volswap/plotting.py`: Publication-quality figure suite (300 DPI PNGs) for all 7 deliverable figure groups plus the 2D validity boundary map.
- `src/heston_volswap/cli.py`: Command-line interface (`check`, `experiments`, `replot`).
- `scripts/run_normal_test.py`: 300,000-path regression check and base-case benchmark.
- `tests/`: Unit and integration tests (`pytest`).

## Quick Start

Install in editable mode into the workspace `.venv`:

```powershell
..\.venv\Scripts\python.exe -m pip install -e ".[dev]" --no-build-isolation --no-deps
```

Run tests:

```powershell
..\.venv\Scripts\pytest.exe -v
```

Run the normal 300,000-path benchmark check:

```powershell
$env:PYTHONPATH="src"
..\.venv\Scripts\python.exe scripts\run_normal_test.py
```

Run the full experiment suite (CSVs + 8 figures in `results/figures/`):

```powershell
$env:PYTHONPATH="src"
..\.venv\Scripts\python.exe -m heston_volswap.cli experiments --n-paths 80000 --out-dir results
```

Re-render figures from saved CSVs without re-running simulations:

```powershell
$env:PYTHONPATH="src"
..\.venv\Scripts\python.exe -m heston_volswap.cli replot --out-dir results
```

## Generated Figures (`results/figures/`)

- `fig1_approx_vs_mc.png`: Exact MC (with 95% CI ribbon) vs. 1st/2nd/3rd-order Taylor strikes across $\sigma$ and $T$.
- `fig2_error_vs_sigma.png`: Signed pricing error (bps, with paired 95% CI bars) and relative error vs. $\sigma$, with Feller boundary ($\sigma_F$) and $\mathrm{RSD}(RV_d) = 0.30$ threshold.
- `fig3_error_vs_maturity.png`: Relative/signed pricing error and $RV_d$ dispersion/skewness across maturities (`1M`–`2Y`).
- `fig4_sampling_frequency.png`: Daily ($N=252$), Weekly ($N=52$), and Monthly ($N=12$) sampling comparison at $T=1\mathrm{Y}$.
- `fig5_2nd_vs_3rd_correction.png`: 2nd-order vs. 3rd-order relative errors and convexity adjustment sizes across $\kappa$ and $\rho$.
- `fig6a_2d_error_heatmaps.png`: 2D $(\sigma \times T)$ relative error heatmaps for 2nd- and 3rd-order approximations across $\kappa \in \{1, 3, 6\}$.
- `fig6b_validity_map.png`: Empirical regime/validity decision map across $(\sigma, T, \kappa)$.
- `fig7_convergence_and_timestep.png`: Monte Carlo path-count convergence (`2k`–`300k`) and Euler $\Delta t$ sensitivity ($1/252$ to $1/5040$) for $\sigma = 0.5$ and $\sigma = 1.5$.
