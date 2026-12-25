# Regime-switching (hidden Markov) models for returns

Volatility clusters because markets move between calm and stressed regimes. A Gaussian hidden
Markov model (Hamilton, 1989) captures this directly: a latent Markov chain selects the
return distribution, and the regime is never observed, only inferred. This project implements the
full toolchain in NumPy/SciPy: exact filtering, smoothing, Viterbi decoding, EM (Baum–Welch)
estimation, model selection, and regime-based variance forecasts.

## Model

$$s_t \in \{0,\dots,K-1\},\quad \Pr(s_t=j\mid s_{t-1}=i)=P_{ij},\qquad r_t\mid s_t=k\ \sim\ \mathcal N(\mu_k,\sigma_k^2).$$

- **Filtering** (Hamilton filter) gives $\Pr(s_t\mid r_{1:t})$ using only past data. Its scale
  factors $c_t=f(r_t\mid r_{1:t-1})$ give the exact log-likelihood $\sum_t\ln c_t$.
- **Smoothing** (forward–backward) gives $\Pr(s_t\mid r_{1:T})$ and the pair probabilities
  $\xi_t(i,j)=\Pr(s_t=i,s_{t+1}=j\mid r_{1:T})$. It uses future data, so it is for analysis, not trading.
- **EM**: with responsibilities $\gamma_t(k)$, the M-step is closed form:
  $\hat\mu_k=\sum_t\gamma_t(k)r_t/\sum_t\gamma_t(k)$, the analogous weighted variance, and
  $\hat P_{ij}=\sum_t\xi_t(i,j)/\sum_t\sum_{j'}\xi_t(i,j')$. The likelihood never decreases.
- **Viterbi** returns the single most probable joint path.
- **Duration**: regimes last $1/(1-P_{kk})$ days on average.
- **Forecast**: with state probabilities $p_t$, the $h$-step predictive law has mixture variance
  $\sum_k q_k(\sigma_k^2+\mu_k^2)-(\sum_k q_k\mu_k)^2$ where $q=p_tP^h$. Variance mean-reverts at the
  rate of the second eigenvalue of $P$.

Practical details: the likelihood is multimodal and unbounded if a state collapses onto a point,
so `fit_hmm` floors the variance and keeps the best of several starts (one deterministic, rest
jittered). States are sorted by volatility so labels are identifiable.

## Files

| File | Purpose |
|---|---|
| `regime.py` | simulation, scaled filter/smoother, Viterbi, EM with multiple starts, BIC/AIC, durations, variance forecasts |
| `test_regime.py` | 11 tests: recursions equal **brute-force enumeration over every state path**, normalisation, no look-ahead in the filter and forecasts, MLE at least as likely as the truth, parameter recovery, sorted states, smoothing beats filtering, BIC order selection, stationary law and durations, forecast limits |
| `run_regime.py` | reproduces every table and the figure (about 15 minutes) |

Run the tests with `pytest regime-switching -q` from the repo root.

## Study (synthetic data)

True model: two states, calm ($\mu=0.05,\ \sigma=0.6$, $P_{00}=0.98$, 50-day duration) and stress
($\mu=-0.10,\ \sigma=1.8$, $P_{11}=0.95$, 20-day duration), in percent per day. Stationary stress
probability is 2/7. Truth is known by construction, so this measures the estimator, not any market.

![Filtered and smoothed stress probability](regime_probabilities.png)

The figure fits one 1,500-day sample (seed 11). The smoothed probability (orange) is crisper than the
filtered one (blue) because it sees what happens next; the filtered one lags regime changes by a few
days. The fitted volatilities were 0.593 and 1.943 against truth 0.6 and 1.8.

### Parameter recovery (100 simulations of 2,500 days)

| Parameter | Truth | Mean estimate | Std dev | RMSE |
|---|---|---|---|---|
| mu_calm | 0.050 | 0.048 | 0.016 | 0.016 |
| mu_stress | -0.100 | -0.092 | 0.071 | 0.072 |
| sigma_calm | 0.600 | 0.600 | 0.010 | 0.010 |
| sigma_stress | 1.800 | 1.796 | 0.055 | 0.055 |
| P_calm,calm | 0.980 | 0.979 | 0.004 | 0.004 |
| P_stress,stress | 0.950 | 0.948 | 0.010 | 0.010 |

Volatilities and persistences are estimated precisely; the stress-regime *mean* is not (standard
deviation 0.07 against a size of 0.10). Means are hard to pin down when volatility is large, which is
why regime models are mainly volatility models.

### BIC order selection (40 simulations each, 2,500 days)

| Data | K=1 | K=2 | K=3 |
|---|---|---|---|
| two-state data | 0 | 40 | 0 |
| Gaussian iid data | 40 | 0 | 0 |

BIC never invents a regime in iid data and never misses the true one here. That is a clean
case: the regimes are far apart in volatility. Real data with smaller gaps will be harder.

### Regime classification accuracy (true parameters, 30 simulations of 3,000 days)

| Method | Uses future data | Accuracy |
|---|---|---|
| always predict the commoner state | no | 0.719 |
| filtered argmax | no | 0.928 |
| smoothed argmax | yes | 0.961 |
| Viterbi path | yes | 0.958 |

The 3-point gap between filtered and smoothed is the price of real-time use. Any backtest that
conditions on smoothed probabilities is contaminated by look-ahead.

### Out-of-sample variance forecasts (30 simulations, 2,000 train and 2,000 test days)

Parameters are fixed from the training window; each forecast conditions only on earlier returns. QLIKE
is against squared returns (lower is better).

| Forecaster | Mean QLIKE | Std dev |
|---|---|---|
| HMM (estimated) | 1.4959 | 0.0485 |
| HMM (true params) | 1.4915 | 0.0494 |
| EWMA 0.94 | 1.6361 | 0.0561 |
| rolling 63d | 1.8062 | 0.0808 |
| constant | 1.8322 | 0.0518 |

The estimated HMM is within 0.005 of the oracle and well ahead of EWMA. This comes with a caveat:
the data are generated by an HMM, so the model is correctly specified. EWMA and rolling windows are
robust to misspecification; the real test is on market data, which this offline study does not use.

## Limitations

- Gaussian emissions understate tails within a regime; fat-tailed or skewed emissions are a natural extension.
- Transition probabilities are constant; time-varying $P$ driven by covariates is the usual upgrade.
- Parameter uncertainty and the label ambiguity of EM mean regimes are not guaranteed to line up with economic ones on real data.
- Everything above is simulated.

## References

Hamilton (1989), *A new approach to the economic analysis of nonstationary time series and the business cycle*;
Rabiner (1989), *A tutorial on hidden Markov models*; Baum et al. (1970).
