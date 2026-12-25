# Extreme value theory for tail risk

A 99.9% VaR asks for the loss exceeded once in four years of daily data. With 1,000 observations the
empirical quantile is the 1st largest loss, and a normal model has no tail to speak of. Extreme value
theory fits only the tail and extrapolates it with a law the theory justifies.

## Method

**Peaks over threshold.** By the Pickands–Balkema–de Haan theorem, for a high enough threshold $u$ the
excesses $L-u$ of a loss $L$ are approximately generalised Pareto:

$$
P(L-u>y\mid L>u)=\Bigl(1+\xi\,\tfrac{y}{\beta}\Bigr)^{-1/\xi},\qquad \xi\ne0 .
$$

$\xi>0$ is a power-law tail with index $1/\xi$ (Student-$t_\nu$ has $\xi=1/\nu$), and $\xi=0$ is exponential.
With $N_u$ exceedances among $n$ observations, inverting the tail gives

$$
\mathrm{VaR}_\alpha=u+\frac{\beta}{\xi}\Bigl[\Bigl(\tfrac{\alpha\,n}{N_u}\Bigr)^{-\xi}-1\Bigr],\qquad
\mathrm{ES}_\alpha=\frac{\mathrm{VaR}_\alpha}{1-\xi}+\frac{\beta-\xi u}{1-\xi},
$$

and ES is infinite when $\xi\ge1$.

**Estimation** (`evt.py`). `fit_gpd` is exact maximum likelihood by Nelder–Mead, started from the
Hosking–Wallis probability-weighted-moment estimate (`fit_gpd_pwm`). `fit_pot` takes the threshold as an empirical
quantile (default 95%). `GPDFit` carries the asymptotic standard errors. `hill_estimator` and `mean_excess`
give the usual threshold diagnostics.

**Conditional EVT (McNeil–Frey).** Raw returns are not i.i.d. because volatility clusters. `rolling_forecasts`
divides window losses by their EWMA volatility, fits the GPD to the standardised residuals, and rescales
by today's volatility forecast: $\mathrm{VaR}_t=\sigma_t\,\mathrm{VaR}^{z}_\alpha$.

## Results

All numbers come from `python run_evt.py` (about 25 s).

### Study 1: estimating a known tail

Losses are i.i.d. Student-$t_3$ ($\xi=1/3$), so the true VaR and ES are exact. Each estimator sees 1,000 draws;
500 replications. "Median ratio" is the median of estimate / truth, and RMSE is of $\log(\text{estimate}/\text{truth})$.

99% (true VaR 4.54, ES 7.00):

| Estimator | VaR median ratio | VaR RMSE | ES median ratio | ES RMSE |
|---|---|---|---|---|
| Historical | 0.98 | 0.11 | 0.95 | 0.20 |
| Gaussian | 0.85 | 0.18 | 0.63 | 0.45 |
| GPD (POT, q=95%) | 1.00 | 0.10 | 0.96 | 0.23 |

99.9% (true VaR 10.21, ES 15.41):

| Estimator | VaR median ratio | VaR RMSE | ES median ratio | ES RMSE |
|---|---|---|---|---|
| Historical | 0.84 | 0.30 | 0.74 | 0.48 |
| Gaussian | 0.50 | 0.68 | 0.36 | 1.00 |
| GPD (POT, q=95%) | 0.95 | 0.28 | 0.88 | 0.50 |

- The Gaussian model understates the 99.9% VaR by half and the ES by almost two thirds.
- Historical simulation is biased low at 99.9% (median ratio 0.84) because it cannot see beyond the sample maximum.
  The GPD removes most of that bias (0.95).
- **The GPD is not a free lunch.** Its RMSE is only slightly better for VaR (0.28 vs 0.30) and no better for ES (0.50 vs 0.48):
  $\xi$ is estimated from about 50 exceedances, and the extrapolation amplifies that error. The gain is bias, not variance.
- The Hill plot (middle panel) is biased above $1/3$ and drifts upward as $k$ grows, the usual
  bias–variance trade-off in choosing the number of order statistics.

### Study 2: rolling out-of-sample backtest

GARCH(1,1) returns with unit-variance $t_4$ innovations ($\omega=2\times10^{-6}$, $a=0.09$, $b=0.90$, seed 3). 4,500 days,
a 1,000-day window, 3,500 out-of-sample days. Kupiec's test p-value is for the hypothesis that the violation rate equals $\alpha$.

| $\alpha$ | Model | Violations | Expected | Rate | Kupiec p |
|---|---|---|---|---|---|
| 1.0% | Historical | 54 | 35 | 1.54% | 0.003 |
| 1.0% | Gaussian | 61 | 35 | 1.74% | 0.000 |
| 1.0% | EVT (unconditional) | 52 | 35 | 1.49% | 0.007 |
| 1.0% | Cond. EVT | 36 | 35 | 1.03% | 0.866 |
| 0.5% | Historical | 33 | 18 | 0.94% | 0.001 |
| 0.5% | Gaussian | 48 | 18 | 1.37% | 0.000 |
| 0.5% | EVT (unconditional) | 32 | 18 | 0.91% | 0.002 |
| 0.5% | Cond. EVT | 19 | 18 | 0.54% | 0.723 |

Fitting a good tail to the wrong distribution does not help: unconditional EVT fails exactly as often as
historical simulation, because the marginal tail is the wrong object when volatility is time-varying. Standardising
first is what fixes coverage. This is one seed, so the Kupiec pass is evidence of consistency, not proof of a better model.

![EVT study](evt.png)

## Tests

`test_evt.py` (16 tests) checks: PWM and MLE parameter recovery and agreement with `scipy.stats.genpareto.fit`; the
likelihood against SciPy's log-pdf and its $\xi\to0$ limit; VaR/ES against closed forms for an exact Pareto
tail and the exponential case; $\mathrm{ES}=\infty$ for $\xi\ge1$; the Hill estimator and $t_4$ tail index; linearity of
the mean excess function; the exact Student-$t$ ES against numerical integration; the median 99.9% VaR over seeds against the
true $t_3$ value; that EWMA volatility and rolling forecasts use no same-day or future data; and Kupiec's test size by simulation.

```bash
pip install -r ../requirements.txt
pytest -q          # from this folder, or from the repo root
python run_evt.py  # regenerates the tables above and evt.png
```
