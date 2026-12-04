# GARCH volatility forecasting

GARCH(1,1) and GJR-GARCH(1,1) estimated by (quasi) maximum likelihood with Gaussian or Student-t
innovations, multi-step variance forecasts, and an out-of-sample comparison against rolling-window
and EWMA baselines using QLIKE/MSE losses, Mincer–Zarnowitz regressions and Diebold–Mariano tests.

## Model

$$r_t = \sigma_t z_t,\qquad \sigma_t^2 = \omega + (\alpha + \gamma\,\mathbf 1[r_{t-1}<0])\,r_{t-1}^2 + \beta\,\sigma_{t-1}^2$$

$\gamma=0$ is GARCH(1,1); $\gamma>0$ lets negative returns raise volatility more (leverage effect).
Persistence is $\alpha+\gamma/2+\beta$ (for symmetric $z_t$), the long-run variance is
$V=\omega/(1-\text{persistence})$, and the $h$-step forecast mean-reverts geometrically:

$$\mathbb E_T[\sigma_{T+h}^2] = V + (\alpha+\gamma/2+\beta)^{h-1}\,(\sigma_{T+1}^2 - V).$$

Forecasts are scored with MSE and QLIKE $=p/f-\ln(p/f)-1$ against the proxy $p=r_t^2$. Both
remain consistent loss functions under a noisy proxy (Patton, 2011); QLIKE is much more
sensitive to under-prediction.

## Files

| File | Purpose |
|---|---|
| `garch.py` | simulation, variance filter, likelihood, `fit_garch`, forecasts, baselines, loss functions, DM and MZ tests |
| `test_garch.py` | 15 tests: filter equals simulated truth, parameter recovery, leverage and fat-tail detection, mean reversion, **no look-ahead** in rolling forecasts, QLIKE minimised at the truth, DM size/power |
| `run_garch.py` | reproduces every table and the figure below |
| `egarch.py`, `multihorizon.py`, `test_egarch.py`, `run_egarch.py` | EGARCH(1,1), exact multi-step forecasts, h-day rolling evaluation, 16 tests, and the EGARCH study |

Run: `pip install -r ../requirements.txt && python run_garch.py` (about 2.5 minutes; mostly the
refits), tests with `pytest garch -q` from the repo root.

## Study (synthetic data, seed 11)

Data are 4500 days from a GJR-GARCH with $\omega=0.02,\ \alpha=0.03,\ \gamma=0.10,\ \beta=0.88$
and $t_7$ innovations (true persistence 0.96, annualised long-run vol about 11.2%). Truth is known, so
the study measures estimator and forecaster quality rather than making claims about a real market.

### In-sample fit (first 3000 days)

| Model | omega | alpha | gamma | beta | nu | persistence | loglik | BIC |
|---|---|---|---|---|---|---|---|---|
| GARCH-N | 0.0352 | 0.093 | 0.000 | 0.828 | - | 0.921 | -2931.4 | 5886.9 |
| GARCH-t | 0.0346 | 0.099 | 0.000 | 0.825 | 7.24 | 0.924 | -2876.2 | 5784.4 |
| GJR-N | 0.0307 | 0.043 | 0.080 | 0.847 | - | 0.930 | -2922.9 | 5877.9 |
| GJR-t | 0.0313 | 0.048 | 0.084 | 0.839 | 7.37 | 0.930 | -2869.6 | 5779.1 |
| truth | 0.02 | 0.03 | 0.1 | 0.88 | 7.0 | 0.960 | | |

BIC selects the correct specification (GJR with t innovations), and the estimated $\nu$ and $\gamma$
are close to the truth. Persistence is underestimated (0.93 vs 0.96) in this sample: the classic
finite-sample downward bias of GARCH persistence, so long-horizon forecasts revert too fast.

### Out-of-sample one-day variance forecasts (3000 days, parameters refit every 21 days)

| Forecaster | QLIKE | MSE | MZ slope | MZ R² | DM vs GJR-t (QLIKE), p |
|---|---|---|---|---|---|
| Rolling 250d | 1.5408 | 1.09 | 0.25 | 0.001 | 0.000 |
| Rolling 60d | 1.4994 | 1.06 | 0.57 | 0.026 | 0.000 |
| EWMA 0.94 | 1.4451 | 1.02 | 0.74 | 0.060 | 0.000 |
| GARCH-N | 1.4181 | 1.00 | 1.09 | 0.067 | 0.004 |
| GJR-t | 1.4085 | 1.00 | 0.92 | 0.071 | - |
| True variance | 1.4064 | 1.01 | 0.76 | 0.070 | 0.524 |

- QLIKE improves from rolling windows to EWMA to GARCH to GJR-t, and every difference to GJR-t is significant.
  GJR-t is statistically indistinguishable from the true conditional variance (DM p = 0.52).
- The MSE column is nearly flat and cannot separate GARCH from GJR-t. QLIKE has far more power to rank forecasts.
- $R^2$ of at most 0.07 even for the *true* variance is not a failure: the proxy $r_t^2$ is extremely noisy.

![Forecasts](garch_forecasts.png)

Left: out-of-sample volatility; GJR-t tracks the true path closely while EWMA lags spikes and
overshoots on the way down. Right: variance forecast term structure from the last in-sample day,
mean-reverting to the long-run level (10.9% annualised under the fitted model).

## EGARCH and multi-horizon evaluation

`egarch.py` adds EGARCH(1,1) (Nelson, 1991), `multihorizon.py` evaluates cumulative $h$-day variance
forecasts, and `run_egarch.py` reproduces the tables below and `egarch_horizons.png` (about 2 minutes).

$$\ln\sigma_{t+1}^2=\omega+\beta\ln\sigma_t^2+\alpha(|z_t|-\mathbb E|z|)+\gamma z_t,\qquad \gamma<0 \Rightarrow \text{leverage}.$$

Variance is positive without parameter constraints. Because $\ln\sigma^2$ is linear in the shocks, the
$h$-step *variance* forecast has an exact form, with $x=\ln\sigma_{T+1}^2$, $S_m=\sum_{j<m}\beta^j$ and
$M(c)=\mathbb E\,e^{c\,g(z)}$, $g(z)=\alpha(|z|-\mathbb E|z|)+\gamma z$:

$$\mathbb E_T[\sigma_{T+h}^2]=\exp\!\big(\beta^{h-1}x+\omega S_{h-1}\big)\prod_{j=0}^{h-2}M(\beta^{j}).$$

For Gaussian $z$, $M$ is closed form ($e^{(a+b)^2/2}\Phi(a+b)+e^{(a-b)^2/2}\Phi(a-b)$ up to the centring term).
For Student-$t$ it is infinite (exponential of a linear term against a polynomial tail), so the code takes the
expectation over the fitted standardised residuals instead. Tests check the closed form against numerical
integration and the multi-step forecast against 200,000 simulated variance paths, and that the
$h=1$ GJR forecast equals the existing rolling forecaster.

### Study (synthetic, 4000 days, forecasts from day 2000, refit every 63 days, $t_7$ innovations)

Two data-generating processes, so each model is correctly specified once and misspecified once. Loss is
mean QLIKE of the cumulative forecast $\sum_{k\le h}\hat\sigma^2_{T+k}$ against $\sum_{k\le h}r_{T+k}^2$
(overlapping windows, so Diebold–Mariano uses $\max(5,2h)$ lags). DM $p$-values are against GJR-t.

| DGP | Forecaster | h=1 | h=5 | h=10 | h=22 |
|---|---|---|---|---|---|
| GJR-t | Rolling 250d | 1.7766 (0.02) | 0.5914 (0.04) | 0.4642 (0.06) | 0.4079 (0.10) |
| GJR-t | EWMA 0.94 | 1.5978 (0.51) | 0.4102 (0.53) | 0.2810 (0.57) | 0.2287 (0.90) |
| GJR-t | GJR-t | 1.6187 | 0.4316 | 0.3039 | 0.2335 |
| GJR-t | EGARCH-t | 1.6218 (0.55) | 0.4385 (0.35) | 0.3089 (0.50) | 0.2342 (0.87) |
| EGARCH-t | Rolling 250d | 1.8125 (0.00) | 0.6132 (0.01) | 0.4764 (0.02) | 0.4185 (0.05) |
| EGARCH-t | EWMA 0.94 | 1.6022 (0.53) | 0.3974 (0.52) | 0.2545 (0.58) | 0.1949 (0.98) |
| EGARCH-t | GJR-t | 1.6185 | 0.4138 | 0.2686 | 0.1955 |
| EGARCH-t | EGARCH-t | 1.6154 (0.76) | 0.4133 (0.97) | 0.2648 (0.72) | 0.1858 (0.15) |

In-sample (first 2000 days), BIC picks the true family in both cases: on the EGARCH-t data EGARCH-t has
BIC 539.6 vs 551.7 for GJR-t (log-likelihood -250.8 vs -256.8); on the GJR-t data GJR-t wins 3811.5 vs 3816.9.

![Horizons](egarch_horizons.png)

What the numbers say, and do not say:

- Out-of-sample, the GARCH-family models beat the 250-day window at every horizon, but **none of them is
  significantly better than EWMA**: all EWMA $p$-values are above 0.5. With one path and 2000 forecast
  origins, a 1-2% QLIKE gap is not detectable. In-sample BIC separates the models; short-horizon
  out-of-sample loss largely does not.
- The correctly specified model is not reliably the best forecaster (EWMA is nominally lowest on GJR-t data).
- Bias (mean realised / mean forecast) of the semi-parametric EGARCH-t forecast is 1.09-1.11 on GJR data and
  1.03-1.04 on its own DGP, i.e. it under-forecasts; GJR-t is 0.93-0.95 on EGARCH data (over-forecasts).
  Misspecification shows up as bias more clearly than as QLIKE.

## Limitations

- One simulated path; the tables are not averaged over seeds, so small gaps (e.g. GARCH-N vs GJR-t) are indicative.
- Estimation uses pure-Python filtering with L-BFGS-B then Nelder–Mead, which is clear but slow; no analytic gradients.
- The multi-horizon study (above) uses one simulated path per DGP and is not averaged over seeds; it also uses synthetic rather than index data.

## Reference

Bollerslev (1986); Nelson (1991), "Conditional heteroskedasticity in asset returns: a new approach", *Econometrica*; Glosten, Jagannathan & Runkle (1993); Patton (2011), "Volatility forecast
comparison using imperfect volatility proxies", *J. Econometrics*.
