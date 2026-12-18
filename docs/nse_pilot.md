# NSE volatility-swap approximation pilot

## Data

The pilot uses real, aligned CSV closes for Nifty 50 and India VIX in
`data/nse/`; it does not synthesize or download market data. After reading and
date-alignment, the sample covers 2008-03-03 to 2026-12-01, with 4,576 rows.
The raw Nifty/VIX inputs had 4,595/4,592 rows; 19 and 16 rows respectively
were dropped by inner-date alignment. There are 136 date intervals longer than
three calendar days. Details are in `results/nse/nse_alignment.csv`.

## Rough calibration

The VIX² AR(1) coefficient gives `kappa = 7.803`, `theta = 0.046740`, and
`sigma = 1.3852`. The Nifty-log-return/standardised-variance-residual
correlation is `rho = -0.00707`. Latest `v_t` is `0.01712`. Flooring was needed
for 130 observations (2.84%). Moving-block bootstrap intervals are reported in
`nse_calibration.csv`.

These are time-series estimates on a physical-measure-style dataset. VIX is
already a risk-neutral 30-day implied-volatility measure, but no option
surface is calibrated here. The parameters are therefore stand-ins and ignore
the variance risk premium. This is not an option calibration.

## Monte Carlo accuracy

The benchmark uses 200k paths, 10 substeps per day, and daily sampling at
1, 3, 6, and 12 months. At the latest fitted `v_t`, the lognormal approximation
is the clearest winner: errors are about `+33`, `+21`, `+9.5`, and `+2.9` vol bp
at 1, 3, 6, and 12 months. Gamma is next at about `-46`, `-63`, `-51`, and
`-28` bp. Second order is less accurate at `-85`, `-101`, `-73`, and `-36` bp;
third order is badly unstable at `+439`, `+460`, `+289`, and `+113` bp.
Monte Carlo paired SEs are about 1.7–2.0 bp in the central cases.

The v10/v90 and low/high `sigma` and `kappa` scenarios are in
`nse_mc_accuracy.csv`. The scenario study shows the 3rd-order expansion
becoming very large, especially in high-`sigma` cases. Differences of a few bp
between lognormal and gamma are small relative to bootstrap/model uncertainty.
The 12-month differences, and the 12-month kappa-end differences, are often too
small relative to Monte Carlo SE to interpret reliably. 5-versus-10-substep
Monte Carlo strikes differ by only about 0.5–2.0 bp.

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
