# Kalman filter for time-varying beta

A random-walk-beta state-space model: Kalman filter, Rauch–Tung–Striebel smoother and Gaussian
maximum likelihood for the noise variances, compared with the usual rolling-window OLS beta.

## Model

$$y_t=\alpha+\beta_t x_t+\varepsilon_t,\quad \varepsilon_t\sim N(0,R),\qquad
\beta_t=\beta_{t-1}+\eta_t,\quad \eta_t\sim N(0,Q).$$

Per step the filter computes the innovation $v_t=y_t-\alpha-x_t\hat\beta_{t|t-1}$ with variance
$F_t=x_t^2P_{t|t-1}+R$, gain $K_t=P_{t|t-1}x_t/F_t$, then $\hat\beta_{t|t}=\hat\beta_{t|t-1}+K_tv_t$ and
$P_{t|t}=(1-K_tx_t)P_{t|t-1}$. The log-likelihood is $\sum_t -\tfrac12[\ln(2\pi F_t)+v_t^2/F_t]$,
maximised over $(\ln Q,\ln R)$. The ratio $Q/R$ sets the effective memory: $Q=0$ recovers full-sample OLS,
large $Q$ tracks every wiggle. Rolling OLS is a fixed-window special case with no principled way to choose the window.

## Files

| File | Purpose |
|---|---|
| `kalman.py` | simulation, filter, RTS smoother, MLE of $(Q,R)$, rolling-OLS baseline |
| `test_kalman.py` | 7 tests: $Q=0$ equals OLS, variance monotonicity, white standardised innovations, smoother beats filter, MLE recovery, Kalman beats rolling OLS, baseline edge case |
| `run_kalman.py` | reproduces the table and figure below (about 30 s) |

Run: `pip install -r ../requirements.txt && python run_kalman.py`; tests with `pytest kalman -q` from the repo root.

## Study (synthetic data)

Paths of 1500 days with $Q=0.004$, $R=0.6$, $x_t\sim N(0,1)$; errors measured after a 250-day burn-in,
averaged over 200 independent paths. $Q,R$ are re-estimated by MLE on every path (the filter never sees the truth).

| Estimator | mean MSE | median MSE |
|---|---|---|
| Kalman filter (MLE q, r) | 0.0497 | 0.0486 |
| Kalman smoother (MLE q, r) | 0.0259 | 0.0253 |
| Rolling OLS 20d | 0.0589 | 0.0577 |
| Rolling OLS 60d | 0.0895 | 0.0863 |
| Rolling OLS 120d | 0.1653 | 0.1581 |
| Rolling OLS 250d | 0.3339 | 0.3131 |

- The filter beats every rolling window, including the best one (20d), which is noisy but the least laggy;
  the smoother (two-sided, so not usable for live hedging) halves the filter's error.
- The MLE of $Q$ is centred on the truth (mean 0.00405, median 0.00389 vs 0.004), though on the single path in the figure
  it comes out at 0.0019: $Q$ is weakly identified from one path.
- The filter's 95% band covers the true beta 94.7% of the time, so its uncertainty is well calibrated when the model is right.

![beta tracking](kalman_beta.png)

Caveat: data are simulated from the model itself, so the filter has a home-field advantage; the comparison
shows the mechanics and the lag/noise trade-off of rolling windows, not performance on real returns.
