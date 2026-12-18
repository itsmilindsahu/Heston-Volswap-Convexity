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
- `src/heston_volswap/plotting.py`: Publication-quality figure suite (300 DPI PNGs).
- `src/heston_volswap/cli.py`: Command-line interface (`check`, `experiments`, `replot`).
- `scripts/run_normal_test.py`: 300,000-path regression check and base-case benchmark.
- `tests/`: Unit and integration tests (`pytest`).
- `figures/`: Pre-generated figures from the experiment suite.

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

Run the full experiment suite (CSVs + figures in `results/`):

```powershell
$env:PYTHONPATH="src"
..\.venv\Scripts\python.exe -m heston_volswap.cli experiments --n-paths 80000 --out-dir results
```

Re-render figures from saved CSVs without re-running simulations:

```powershell
$env:PYTHONPATH="src"
..\.venv\Scripts\python.exe -m heston_volswap.cli replot --out-dir results
```

## NSE real-data pilot

Run the one-script NSE comparison from the repository root:

```powershell
..\.venv\Scripts\python.exe scripts\nse_pilot.py --n-bootstrap 400
```

The script requires real files at `data/nse/nifty50_daily.csv` and
`data/nse/vix_daily.csv`. It stops if either is missing or unreadable.
Results and plots are written to `results/nse/`; summary: [docs/nse_pilot.md](docs/nse_pilot.md).

### NSE findings

The aligned Nifty 50 and India VIX sample contains 4,576 trading-day rows from
2008-03-03 to 2026-12-01. The rough Heston stand-in calibration gave
\(\kappa=7.803\), \(\theta=0.046740\), \(\sigma=1.3852\), and
\(\rho=-0.00707\). Variance-state flooring was needed for 130 observations
(2.84%). These are time-series estimates, not option-calibrated risk-neutral
parameters.

Using 200k Monte Carlo paths and 10 substeps per day, the lognormal moment
approximation won at the latest fitted variance state. Its signed errors were
+33, +21, +9.5, and +2.9 vol bp at 1, 3, 6, and 12 months. Gamma was usually
second; 2nd order underestimated more strongly, while 3rd order was unstable
and overestimated by hundreds of bp in the wide distributions.

For 217 non-overlapping 21-day Nifty realised-variance windows, sample
\(\mathbb{E}[\sqrt{RV}]\) was 16.886%. The lognormal result was closest at
16.428%, followed by gamma at 13.810%, 2nd order at 10.838%, and 3rd order at
62.179%. The VIX-versus-later-realised-volatility chart is interpreted as
variance risk premium plus forecast error, not approximation error.

![NSE Monte Carlo approximation errors](results/nse/nse_mc_errors.png)

![India VIX versus subsequent realised volatility](results/nse/nse_vix_vs_realised.png)

![NSE Heston time-step sensitivity](results/nse/nse_timestep_sensitivity.png)

## Results & Figures

### 1. Approximation vs. Monte Carlo Pricing
Exact MC (with 95% CI band) compared against 1st-, 2nd-, and 3rd-order Taylor strikes across vol-of-vol $\sigma$ and maturity $T$.

![Approximation vs Monte Carlo Pricing](figures/fig1_approx_vs_mc.png)

### 2. Pricing Error vs. Volatility of Volatility ($\sigma$)
Signed pricing error in volatility bps (with paired 95% CI bars) and absolute relative error across $\sigma$, highlighting the Feller boundary ($\sigma_F = 0.49$) and $\mathrm{RSD}(RV_d) = 0.30$ threshold.

![Pricing Error vs Vol-of-Vol](figures/fig2_error_vs_sigma.png)

### 3. Pricing Error vs. Maturity ($T$)
Relative and signed pricing errors alongside $\mathrm{RSD}(RV_d)$ and skewness across maturities from 1 month to 2 years.

![Pricing Error vs Maturity](figures/fig3_error_vs_maturity.png)

### 4. Discrete Sampling Frequency Comparison ($T = 1\mathrm{Y}$)
Comparison across daily ($N=252$), weekly ($N=52$), and monthly ($N=12$) observation schedules.

![Sampling Frequency Comparison](figures/fig4_sampling_frequency.png)

### 5. Second-Order vs. Third-Order Correction Across $\kappa$ and $\rho$
Relative pricing errors and convexity adjustment magnitudes (bps) across mean reversion $\kappa$ and correlation $\rho$.

![Second-Order vs Third-Order Correction](figures/fig5_2nd_vs_3rd_correction.png)

### 6. Two-Dimensional Accuracy Heatmaps & Empirical Validity Map
2D $(\sigma \times T)$ relative error heatmaps for 2nd- and 3rd-order Taylor approximations and the resulting decision map across $\kappa \in \{1, 3, 6\}$.

![2D Accuracy Heatmaps](figures/fig6a_2d_error_heatmaps.png)

![Empirical Validity Map](figures/fig6b_validity_map.png)

### 7. Monte Carlo Convergence & Time-Step Sensitivity
Path-count convergence (`2k`–`300k` paths with 95% CI band) and Euler $\Delta t$ sensitivity ($1/252$ to $1/5040$) in both base ($\sigma=0.5$) and Feller-violating ($\sigma=1.5$) regimes.

![Convergence and Time-Step Sensitivity](figures/fig7_convergence_and_timestep.png)
