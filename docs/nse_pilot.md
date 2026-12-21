# NSE volatility-swap approximation pilot

## Data

The pilot uses real, aligned CSV closes for Nifty 50 and India VIX in
`data/nse/`; it does not synthesize or download market data. After reading and
date-alignment, the sample covers 2008-03-03 to 2026-12-01, with 4,576 rows.
The raw Nifty/VIX inputs had 4,595/4,592 rows; 19 and 16 rows respectively
were dropped by inner-date alignment. There are 136 date intervals longer than
three calendar days. Details are in `results/nse/nse_alignment.csv`.

## Rough calibration

The VIX^2 AR(1) coefficient gives `kappa = 7.803` (95% CI 2.24 to 12.79),
`theta = 0.046745` (0.0402 to 0.0547), `sigma = 1.3851` (0.97 to 1.79), and
`rho = -0.360` (-0.45 to -0.27). Latest `v_t` is `0.01712`.

The moving-block bootstrap resamples observed transition rows (VIX^2 today,
VIX^2 next day, Nifty return), so block joins create no artificial jumps.
Flooring was needed for 130 observations (2.84%); floored states are excluded
from `rho` because they cannot be standardised.

`sigma` is sensitive to the estimator: averaging squared residuals divided by
`v_t dt` over non-floored days gives about 0.76. Treat it as a model
uncertainty not covered by the bootstrap interval.

These are time-series estimates. VIX is a risk-neutral implied-volatility
measure, but no option surface is calibrated, and the variance risk premium is
ignored.

## Monte Carlo accuracy

The benchmark uses 200k paths, 10 substeps per day and daily sampling. At the
latest `v_t`, errors at 1, 3, 6 and 12 months are: lognormal `+32`, `+21`,
`+11`, `+3.5` bp; gamma `-50`, `-62`, `-50`, `-27` bp; 2nd order `-91`, `-100`,
`-72`, `-35` bp; 3rd order `+470`, `+457`, `+276`, `+107` bp. Standard errors
use antithetic pair averages (0.8 to 2.4 bp).

Lognormal has the smallest absolute error in 27 of 28 scenarios; gamma wins the
1-month v90 case. In the low-`kappa` scenarios lognormal error reaches about
99 bp and 3rd order fails by thousands of bp. The 5-versus-10-substep
differences (0.4 to 1.7 bp) are within Monte Carlo noise.

## Model-free 21-day check

The Nifty 21-day non-overlapping windows give 217 realised-variance windows.
The sample mean of square-root RV is `16.886%` annualised volatility. The
four moment-based approximations are 10.838% (2nd), 62.179% (3rd), 16.428%
(lognormal), and 13.810% (gamma). Lognormal is closest, by about 46 bp, and
its bootstrap difference CI includes zero only marginally. Gamma is about
308 bp low. The 2nd-order result is 605 bp low, while 3rd order is 4,529 bp
high and clearly unusable in this real sample.

The separate VIX-at-window-start versus subsequent-realised-volatility plot is
labelled as variance risk premium plus forecast error, not approximation error.
It does not test the four moment approximations.

## Sensitivity to the sigma estimator

`scripts/sigma_sensitivity.py` reruns the latest-`v_t` case under five estimators
of `sigma` (200k paths). Results are in `results/nse/nse_sigma_sensitivity.csv`.
The estimates range from 0.47 to 1.39, and the baseline is the largest. The
1-month lognormal error moves from +32 bp (baseline) to +1.5 bp (median-based),
and the MC strike from 0.138 to 0.153. Lognormal has the smallest absolute error
for every estimator and maturity. Error sizes therefore depend strongly on the
estimator, while the ranking at this variance state does not.

## Option calibration

`scripts/calibrate_options.py` fits Heston to one day of index option prices.
Before the snapshot below, it had been tested on synthetic prices only.
The proxy results above remain time-series estimates.

## Nifty option calibration snapshot

Trade date **2026-07-28**. The source is the local NSE FO bhavcopy archive
`../vrp/data/raw/bhavcopy/BhavCopy_NSE_FO_0_0_0_20260728_F_0000.csv.zip`
(SHA-256 `3A8B51EAE05FB48755BB90768123C3B1A59B3716E92E739E42E79EA783C1162B`).
The snapshot contains NIFTY index options (IDO). Prices are the recorded
`ClsPric` values. Expiry uses the actual expiry date and ACT/365.
No market prices were generated or filled.

Of 1,614 raw rows, none had a zero close, 673 had zero trading volume and
210 expired that day. These counts overlap. Excluding zero-volume and
nonpositive-time contracts leaves 754 observed closes. Zero volume is a
staleness warning. The daily file cannot establish the age or simultaneity
of traded closes. See [the data check](../results/nse/nse_option_data_check.csv)
for every expiry, including those without enough pairs for parity.

Parity errors are in Nifty price points. The near-ATM regression uses up to
10 paired strikes with the smallest absolute call-minus-put difference,
as in the calibration script. The all-pairs RMSE uses that same fitted line.
The CSV also gives implied discount factors and forwards. Sparse or asynchronous
quotes can make these estimates unstable. Expiries with fewer than three
paired strikes cannot be calibrated.

### Quote audit

| Expiry | Raw | Zero close | No trade | Included | Pairs | Parity RMSE near / all |
|---|---:|---:|---:|---:|---:|---:|
| 2026-07-28 | 210 | 0 | 23 | 0 | 0 | — |
| 2026-08-04 | 186 | 0 | 33 | 153 | 60 | 1.83 / 11.78 |
| 2026-08-11 | 184 | 0 | 64 | 120 | 33 | 2.00 / 15.98 |
| 2026-08-18 | 166 | 0 | 78 | 88 | 20 | 5.59 / 8.77 |
| 2026-08-25 | 206 | 0 | 43 | 163 | 64 | 4.77 / 17.54 |
| 2026-09-01 | 160 | 0 | 122 | 38 | 9 | 12.57 / 12.57 |
| 2026-09-29 | 208 | 0 | 83 | 125 | 38 | 7.31 / 66.12 |
| 2026-12-29 | 48 | 0 | 10 | 38 | 14 | 9.31 / 17.08 |
| 2027-03-30 | 23 | 0 | 12 | 11 | 3 | 0.54 / 0.54 |
| 2027-06-29 | 24 | 0 | 23 | 1 | 0 | — |
| 2027-12-28 | 33 | 0 | 19 | 14 | 4 | 4.01 / 4.01 |
| 2028-06-27 | 23 | 0 | 23 | 0 | 0 | — |
| 2028-12-26 | 28 | 0 | 26 | 2 | 0 | — |
| 2029-06-26 | 23 | 0 | 23 | 0 | 0 | — |
| 2029-12-24 | 26 | 0 | 26 | 0 | 0 | — |
| 2030-06-25 | 22 | 0 | 22 | 0 | 0 | — |
| 2030-12-31 | 22 | 0 | 22 | 0 | 0 | — |
| 2031-06-24 | 22 | 0 | 21 | 1 | 0 | — |

The included column excludes same-day expiry. See the CSV for
expired counts. No-trade and expired counts may overlap.

### Fit

The original fixed Fourier cutoff of 300 produced two negative prices.
At seven days the characteristic function still had magnitude 0.023 at
that cutoff. The pricing routine now extends the integration range until
the Heston and Black characteristic functions have decayed, and uses a
Black control variate with composite Gauss-Legendre quadrature.
A regression test compares short-expiry prices with independent weighted
quadrature. The calibration and all option-based results below were rerun.

The unchanged calibration filters retained 473 OTM quotes.
Parameters are `kappa = 30.000000`, `theta = 0.016479`,
`sigma = 1.484259`, `rho = -0.296447`, `v0 = 0.012966`.
**Kappa hits its upper bound** (30).
The price/vega residual RMSE is 0.940 volatility points.
The actual IV RMSE is **1.771 volatility points**
across all 473 quotes, with 0 invalid model IVs.
The 2026-08-04 fit remains poor, especially in the wings. A one-factor
Heston model may fit short expiries poorly.

| Expiry | Quotes | Invalid model IV | IV RMSE, vol points | Price/vega RMSE, vol points |
|---|---:|---:|---:|---:|
| 2026-08-04 | 93 | 0 | 3.654 | 1.635 |
| 2026-08-11 | 87 | 0 | 1.278 | 0.968 |
| 2026-08-18 | 68 | 0 | 0.496 | 0.499 |
| 2026-08-25 | 97 | 0 | 0.688 | 0.608 |
| 2026-09-01 | 28 | 0 | 0.513 | 0.517 |
| 2026-09-29 | 78 | 0 | 0.348 | 0.330 |
| 2026-12-29 | 10 | 0 | 0.603 | 0.586 |
| 2027-03-30 | 5 | 0 | 0.687 | 0.680 |
| 2027-12-28 | 7 | 0 | 1.438 | 1.401 |

![Market and Heston implied volatility by calibrated expiry](../results/nse/nse_option_iv.png)
[Quote-level values](../results/nse/nse_option_iv.csv) and
[expiry summaries](../results/nse/nse_option_iv_summary.csv) are available.

### Volatility-swap strikes versus the retained VIX proxy

One date is a snapshot. Option-implied parameters are risk-neutral and
may differ from time-series proxy estimates. The comparison uses each
calibration's own initial variance. MC uses 200,000 antithetic paths,
10 Euler substeps per trading day and daily return sampling on a 252-day
year. Approximation moments are estimated from the same simulated RV paths
as the benchmark. Errors are approximation minus MC in volatility bp.
The proxy rows reproduce the existing latest-state results above.

| Months | Calibration | MC | 2nd (error bp) | 3rd (error bp) | Lognormal (error bp) | Gamma (error bp) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | VIX proxy | 0.137658 | 0.128597 (-90.60) | 0.184689 (+470.31) | 0.140874 (+32.16) | 0.132685 (-49.73) |
| 1 | Options | 0.110888 | 0.105351 (-55.37) | 0.135926 (+250.39) | 0.111961 (+10.73) | 0.107273 (-36.14) |
| 3 | VIX proxy | 0.163025 | 0.153057 (-99.68) | 0.208746 (+457.21) | 0.165161 (+21.36) | 0.156850 (-61.75) |
| 3 | Options | 0.119403 | 0.117342 (-20.61) | 0.126027 (+66.24) | 0.119597 (+1.94) | 0.117805 (-15.98) |
| 6 | VIX proxy | 0.180790 | 0.173607 (-71.82) | 0.208422 (+276.32) | 0.181848 (+10.58) | 0.175802 (-49.88) |
| 6 | Options | 0.123066 | 0.122310 (-7.56) | 0.124991 (+19.25) | 0.123088 (+0.22) | 0.122436 (-6.30) |
| 12 | VIX proxy | 0.194924 | 0.191460 (-34.65) | 0.205580 (+106.56) | 0.195276 (+3.51) | 0.192251 (-26.73) |
| 12 | Options | 0.125492 | 0.125262 (-2.29) | 0.125980 (+4.88) | 0.125496 (+0.04) | 0.125294 (-1.97) |

[Option-calibrated MC results](../results/nse/nse_option_mc.csv) include
MC standard errors. The boundary estimate and sparse long-dated quotes limit
confidence in extrapolation. These comparisons measure approximation error
under the fitted model, not realised market pricing error.

### Reproduction

Run from `heston_volswap_convexity` with the local archive available at the
path above. Set `OPENBLAS_NUM_THREADS=1` for the calibration if desired.

```powershell
$source = '../vrp/data/raw/bhavcopy/BhavCopy_NSE_FO_0_0_0_20260728_F_0000.csv.zip'
python scripts/extract_nse_snapshot.py $source
python scripts/calibrate_options.py data/nse/option_chain.csv
python scripts/nse_option_pilot.py $source
```
