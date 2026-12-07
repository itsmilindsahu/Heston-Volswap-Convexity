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
- `src/heston_volswap/experiments.py`: Experiments 1–6 ($\sigma$, $T$, $\kappa$, $\rho$, sampling frequency, and $\sigma \times T \times \kappa$ grid) and diagnostic plotting.
- `src/heston_volswap/cli.py`: Command-line interface (`check`, `experiments`).
- `scripts/run_normal_test.py`: 300,000-path Section 5 regression check and base-case benchmark.
- `tests/`: Unit and integration tests (`pytest`).

## Quick Start

Install in editable mode into the workspace `.venv`:

```powershell
..\.venv\Scripts\python.exe -m pip install -e ".[dev]" --no-build-isolation
```

Run tests:

```powershell
..\.venv\Scripts\pytest.exe -v
```

Run the normal 300,000-path benchmark check:

```powershell
..\.venv\Scripts\python.exe scripts\run_normal_test.py
```
