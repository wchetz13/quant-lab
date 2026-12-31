# Backtest statistics: Sharpe inference, Deflated Sharpe and PBO

How much should you believe the best backtest out of many? This project implements the standard
corrections from Bailey & López de Prado: standard errors of the Sharpe ratio under skewed and
fat-tailed returns (PSR), the minimum track record length, the Deflated Sharpe Ratio (DSR) that
accounts for the number of trials, and the Probability of Backtest Overfitting (PBO) from
combinatorially symmetric cross-validation (CSCV).

## Method

Per-period Sharpe ratio $\widehat{SR}$ from $n$ observations with skewness $\gamma_3$ and raw kurtosis $\gamma_4$:

$$\operatorname{Var}(\widehat{SR}) \approx \frac{1-\gamma_3\,\widehat{SR}+\tfrac{\gamma_4-1}{4}\widehat{SR}^2}{n-1},\qquad
\text{PSR}(SR^*)=\Phi\!\left(\frac{\widehat{SR}-SR^*}{\sqrt{\operatorname{Var}(\widehat{SR})}}\right).$$

Selecting the best of $N$ unskilled trials inflates the Sharpe ratio. With cross-sectional variance
$V$ of the trial Sharpe ratios, the expected maximum under the null is

$$SR_0 \approx \sqrt{V}\Big[(1-\gamma)\,\Phi^{-1}\!\big(1-\tfrac1N\big)+\gamma\,\Phi^{-1}\!\big(1-\tfrac1{Ne}\big)\Big],$$

($\gamma$ = Euler–Mascheroni constant) and $\text{DSR}=\text{PSR}(SR_0)$.

CSCV cuts the $T\times N$ return matrix into $S$ blocks, and for each of the $\binom{S}{S/2}$ splits picks
the in-sample best strategy and records its relative out-of-sample rank $\omega$. PBO is the share of
splits with $\operatorname{logit}(\omega)\le 0$, i.e. the in-sample winner is at or below the out-of-sample median.

## Files

| File | Purpose |
|---|---|
| `backtest_stats.py` | Sharpe, SE, PSR, minimum track record, expected max Sharpe, DSR, CSCV PBO, simulator |
| `test_backtest_stats.py` | 12 tests: Lo's formula, SE vs Monte Carlo, PSR uniform under the null, track-record length round trip, expected max vs simulation, DSR deflates and detects skill, PBO low for skill and near 0.5 for noise |
| `run_study.py` | reproduces every table and the figure below (about 15 s) |

Run: `pip install -r ../requirements.txt && python run_study.py`; tests with `pytest backtest-stats -q` from the repo root.

## Study (synthetic Gaussian returns, unit daily vol, T = 1000 days)

Annualised Sharpe ratios use $\sqrt{252}$.

### Best of N noise strategies (T=1000 daily obs, unit-vol, true SR = 0), 200 repeats
| N | mean best ann. SR | mean PSR(0) | mean DSR | share DSR>0.95 | share PSR>0.95 |
|---|---|---|---|---|---|
| 1 | -0.02 | 0.491 | 0.491 | 0.030 | 0.030 |
| 10 | 0.80 | 0.915 | 0.512 | 0.000 | 0.425 |
| 100 | 1.25 | 0.990 | 0.492 | 0.000 | 0.995 |
| 1000 | 1.63 | 0.999 | 0.491 | 0.000 | 1.000 |

### One true edge (ann. SR 1.0, i.e. 0.063/day) hidden among N-1 noise strategies
| N | selected the true edge | DSR of selection (median) | PBO (mean of 20 datasets) |
|---|---|---|---|
| 10 | 61% | 0.665 | 0.390 |
| 100 | 31% | 0.517 | 0.373 |

### PBO: all noise, N strategies (T=1000, 10 slices), mean over 20 datasets
| N | PBO |
|---|---|
| 5 | 0.707 (range 0.31-1.00) |
| 20 | 0.545 (range 0.23-0.87) |
| 100 | 0.458 (range 0.15-0.85) |

### Minimum track record (Gaussian, 95% confidence, vs SR 0)
| ann. SR | years of daily data |
|---|---|
| 0.5 | 10.8 |
| 1.0 | 2.7 |
| 2.0 | 0.7 |

![Overfitting diagnostics](overfitting.png)

## Reading the results

* Selecting the best of $N$ pure-noise strategies produces an annualised Sharpe of 0.8 at $N=10$, 1.25 at $N=100$
  and 1.63 at $N=1000$. The naive PSR is then above 0.99 for $N\ge100$, so it calls almost every such "discovery" significant.
* The DSR benchmarks against the expected maximum of the trials. Its mean stays near 0.5 and it never exceeds 0.95 in these
  200 repeats, which is the behaviour a calibrated test should show under the null.
* With one real edge (annualised SR 1.0) hidden among noise, the edge is the in-sample winner in 61% of runs at $N=10$ but
  only 31% at $N=100$. The median DSR of the winner stays well below 0.95 in both cases, so this much data cannot confirm the edge once the search is that wide.
* PBO is a noisy statistic on a single dataset (range 0.15 to 0.85 across datasets at $N=100$). On pure noise its dataset average is 0.71, 0.55 and 0.46 for $N=5, 20, 100$, roughly the coin-flip level 0.5. It
  is not a p-value, and it is unreliable when the strategy set is small or very correlated.

## Caveats

The formulas assume i.i.d. returns and independent trials. Real strategy variants are correlated, so the effective $N$ is
smaller than the raw count and $V$ should be estimated from the trials actually run. Results here come from synthetic data only.

## References

Bailey & López de Prado (2012), *The Sharpe Ratio Efficient Frontier*; Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*;
Bailey, Borwein, López de Prado & Zhu (2017), *The Probability of Backtest Overfitting*; Mertens (2002).
