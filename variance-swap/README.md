# Variance swaps and model-free replication

A variance swap pays $N_{var}\,(RV - K_{var})$ at expiry, where $RV = \frac{252}{n}\sum_i \ln^2(S_i/S_{i-1})$.
Its fair strike needs no volatility model: a static strip of out-of-the-money options replicates it.
This project implements the replication, measures its error, and shows where it fails.

## The math

For any $F>0$,

$$\ln\frac{S_T}{F} = \frac{S_T-F}{F} - \int_0^F \frac{(K-S_T)^+}{K^2}\,dK - \int_F^\infty \frac{(S_T-K)^+}{K^2}\,dK .$$

Taking risk-neutral expectations with $F=Se^{(r-q)T}$ (so $E[S_T-F]=0$) and using $\ln S_T$'s
dynamics $d\ln S = (r-q-\tfrac12\sigma_t^2)dt+\sigma_t dW$ for continuous paths,

$$K_{var}=\frac{2}{T}\,E\!\left[\int_0^T\sigma_t^2dt\right] = \frac{2e^{rT}}{T}\left[\int_0^F\frac{P(K)}{K^2}dK+\int_F^\infty\frac{C(K)}{K^2}dK\right].$$

This is also the VIX construction. `cboe_fair_variance` implements the discrete CBOE estimator with its
$-\tfrac1T(F/K_0-1)^2$ correction; `replicate_fair_variance` integrates by trapezoid on any strike grid.

Under Heston the fair variance is available exactly,
$K_{var}=\theta+(v_0-\theta)\frac{1-e^{-\kappa T}}{\kappa T}$, which gives an independent check on the strip.

## What the code shows

Run `python run_study.py` (a few seconds). All numbers below are its output. Heston parameters
$v_0=0.04,\ \kappa=1.5,\ \theta=0.06,\ \xi=0.6,\ \rho=-0.7$, $T=0.25$, $r=3\%$, $q=1\%$. Option prices come from the COS pricer in `../heston`.

![study](variance_swap_study.png)

**1. Truncation and discretisation.** The analytic fair variance is 0.043322 (fair vol 20.81%).
A dense strip spanning ±6 standard deviations recovers it to $0.2\times10^{-4}$ in variance. Cutting the
wings is the dominant error and always biases the estimate down (−205, −102, −30, −3 ×10⁻⁴ for ±0.5, 1, 2, 4 sd at
$dK=0.1$): the $1/K^2$ weight still gives real mass to the left tail, where a skewed market puts its
variance. Coarse spacing ($dK=10$) adds a positive trapezoid bias on the convex $1/K^2$ integrand that
partly cancels truncation, so a small error with a coarse grid is luck, not accuracy.

**2. The skew premium.** The strip-implied fair vol is 20.814% against 19.294% for the at-the-forward
Black–Scholes implied vol: 1.52 vol points. Under a negative-skew smile, quoting variance swaps off ATM vol would be badly short.

**3. Jumps break exact replication.** The log contract replicates $\sigma^2+2\lambda(\kappa-\mu_J)$
in a Merton model, while realised variance is $\sigma^2+\lambda(\mu_J^2+\delta^2)$. The gap is
$\lambda E[2(e^J-1-J)-J^2]\approx \lambda E[J^3]/3$: replication understates realised variance
after crash-like jumps ($\mu_J=-0.2$: 24.90% against 25.50%, −0.59 vol points) and overstates it after up-jumps.
The Monte Carlo tests confirm both formulas to within sampling error.

**4. Monte Carlo cross-check.** Full-truncation Euler on Heston (20,000 paths, 63 steps) gives
$E[RV]=0.043497\pm0.000234$ against the analytic 0.043322.

## Layout

```
varswap.py        replication, CBOE estimator, Heston fair variance, Merton jump gap
test_varswap.py   12 tests: flat-vol limit, CBOE estimator, bias signs, Heston strip vs analytic, jump MC
run_study.py      tables and figure above
```

`pip install -r requirements.txt && pytest -q` from the repository root. The tests and study import the
COS pricer from the sibling `heston/` folder.
