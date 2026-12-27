# Realized volatility estimators

Variance estimators from daily OHLC bars (Parkinson, Garman–Klass, Rogers–Satchell, Yang–Zhang) and
from intraday returns (realized variance, two-scale realized variance, bipower variation), with
simulation studies of efficiency, drift bias, microstructure noise and jumps.

## Models

For a driftless Brownian log-price with daily variance $\sigma^2$, with $o,h,l,c$ the log open, high, low, close:

$$\hat\sigma^2_{CC}=(c-o)^2,\quad
\hat\sigma^2_{P}=\frac{(h-l)^2}{4\ln 2},\quad
\hat\sigma^2_{GK}=\tfrac12(h-l)^2-(2\ln2-1)(c-o)^2,$$
$$\hat\sigma^2_{RS}=(h-c)(h-o)+(l-c)(l-o).$$

Parkinson and Garman–Klass assume zero drift; Rogers–Satchell is unbiased under any constant drift.
Yang–Zhang adds overnight gaps and combines the three components with the minimum-variance weight $k$:

$$\hat\sigma^2_{YZ}=\hat\sigma^2_{o}+k\,\hat\sigma^2_{c}+(1-k)\,\overline{RS},\qquad k=\frac{0.34}{1.34+\frac{n+1}{n-1}}.$$

High frequency, with $n$ returns $r_i$ per day. Realized variance $RV=\sum r_i^2$ is consistent for
integrated variance, but with i.i.d. noise of variance $\omega^2$ it picks up a bias $2n\omega^2$ that
grows with sampling frequency. The two-scale estimator averages $K$ sparse-grid RVs and subtracts a
scaled all-tick RV to remove the bias (Zhang–Mykland–Aït-Sahalia, 2005):

$$TSRV=\Big(\overline{RV}^{(K)}-\tfrac{\bar n}{n}RV^{(all)}\Big)\Big/\Big(1-\tfrac{\bar n}{n}\Big),\qquad \bar n=\tfrac{n-K+1}{K}.$$

Bipower variation $BV=\frac{\pi}{2}\sum|r_i||r_{i-1}|$ is robust to finite-activity jumps, so
$(RV-BV)^+/RV$ is a simple estimate of the jump share of variance (Barndorff-Nielsen–Shephard, 2004).

## Files

| File | Purpose |
|---|---|
| `realized_vol.py` | path simulation (optional drift and noise), all estimators |
| `test_realized_vol.py` | 15 tests: known values, unbiasedness, efficiency ratios, drift robustness, overnight gaps, noise bias $2n\omega^2$ and TSRV correction, jump robustness |
| `run_realized_vol.py` | reproduces every table and the figure below (about 5 seconds) |

Run `pip install -r ../requirements.txt && python run_realized_vol.py`; tests with `pytest realized-vol -q` from the repo root.

## Results (synthetic data)

### 1. Efficiency and discrete-monitoring bias (σ = 0.02 per day, 20 000 days, driftless)

Efficiency is $\mathrm{Var}(\hat\sigma^2_{CC})/\mathrm{Var}(\hat\sigma^2)$. Theoretical continuous-monitoring values are 5.2 (Parkinson) and 7.4 (Garman–Klass).

| Steps/day | Close-close | Parkinson | Garman–Klass | Rogers–Satchell |
|---|---|---|---|---|
| 20 | bias -0.2%, eff 1.0 | bias -25.9%, eff 6.2 | bias -35.8%, eff 11.3 | bias -36.9%, eff 7.8 |
| 100 | bias +1.8%, eff 1.0 | bias -12.2%, eff 5.6 | bias -17.6%, eff 9.2 | bias -18.0%, eff 6.9 |
| 500 | bias -0.4%, eff 1.0 | bias -6.1%, eff 5.1 | bias -8.2%, eff 8.1 | bias -8.3%, eff 6.4 |
| 2000 | bias +0.5%, eff 1.0 | bias -2.6%, eff 5.0 | bias -3.8%, eff 7.6 | bias -3.9%, eff 6.0 |

Range estimators are 5–8x more efficient than close-to-close, converging to theory as monitoring
becomes continuous. The price is a **downward bias** because the observed high/low of a discretely
sampled path miss the true extremes (the bias shrinks like $1/\sqrt{\text{steps}}$). Real daily bars are
built from a finite number of trades, so range estimators on illiquid assets are biased low. The
apparent "efficiency above theory" at 20 steps is the same effect: a biased estimator also has lower variance.

### 2. Drift (σ = 0.01 per day, 3000 steps, 10 000 days)

| Daily drift (in σ units) | Parkinson | Garman–Klass | Rogers–Satchell |
|---|---|---|---|
| 0 | -1.7% | -3.2% | -3.6% |
| 1 | +34.8% | +9.5% | -4.3% |
| 2 | +143.9% | +45.5% | -6.1% |

A drift of one daily σ is large but not unheard of in a trending or news-driven session; Parkinson
overstates variance by a third while Rogers–Satchell is nearly unaffected.

### 3. Microstructure noise and the signature plot, and 4. jumps

![signature plot and jump share](realized_vol.png)

With 23 400 observations per day and noise standard deviation 0.05% (5 bp) against a 1% daily volatility,
all-tick RV overstates variance 118x. Sampling sparsely reduces the bias at the cost of discarding data:

| Sampling interval (s) | 1 | 5 | 30 | 120 | 300 | 1200 |
|---|---|---|---|---|---|---|
| RV / true variance | 117.98 | 24.47 | 4.93 | 2.00 | 1.41 | 1.08 |

TSRV with $K=300$ uses all ticks and gives **0.99** of the true variance.

Jump study (one 3% jump on half of the days, σ = 1% per day): RV is 10.0x the true variance on jump
days while BV is 1.11x (the small excess is the jump leaking into the two adjacent cross-products);
the mean estimated jump share is 0.89 on jump days and 0.00 on clean days.

## Caveats

- Everything is simulated; real prices have intraday seasonality, stochastic volatility and non-i.i.d. noise.
- TSRV assumes i.i.d. noise independent of the price; with serially correlated noise use realized kernels or pre-averaging.
- Yang–Zhang is implemented over a window of whole days and needs open/high/low/close in log prices.
