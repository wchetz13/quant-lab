# Factor models: regressions, GRS and Fama–MacBeth

Linear factor pricing tools in plain NumPy/SciPy, with simulation studies that show when the
standard inference breaks. Data are synthetic (true alphas, betas and premia are known); the
Ken French library was not reachable from the build environment, so nothing here is a claim about
a real market. The functions take any `(T, N)` excess-return and `(T, K)` factor arrays.

## Model

$$r_{it} = \alpha_i + \boldsymbol\beta_i^\top \mathbf f_t + \varepsilon_{it},\qquad
\mathbb E[r_i] = \boldsymbol\beta_i^\top \boldsymbol\lambda \;\;(\alpha_i = 0).$$

- **Time-series regression** (`ols`): classical and Newey–West HAC standard errors,
  $\hat V = (X^\top X)^{-1}\hat S (X^\top X)^{-1}$ with Bartlett-weighted autocovariances; zero lags gives White's HC0.
- **GRS test** (`grs_test`): jointly tests $\alpha_1=\dots=\alpha_N=0$,
  $$F=\frac{T-N-K}{N}\,\frac{\hat\alpha^\top\hat\Sigma^{-1}\hat\alpha}{1+\hat\mu_f^\top\hat\Omega^{-1}\hat\mu_f}\sim F(N,\,T-N-K)$$
  under i.i.d. normal errors. It is exact in finite samples and needs $T>N+K$.
- **Fama–MacBeth** (`fama_macbeth`): each period regress the cross-section of returns on betas, average the
  slopes $\hat\lambda_t$, and take standard errors from their time series.

## Files

| File | Purpose |
|---|---|
| `factors.py` | simulation, OLS with classical/HAC errors, GRS, first-pass betas, Fama–MacBeth |
| `test_factors.py` | 13 tests: OLS vs normal equations and `scipy.stats.linregress`, HC0 identity, HAC positive semidefinite and better coverage, GRS equals its single-asset closed form, GRS size ≈ 5% and power, omitted-factor rejection, Fama–MacBeth recovery |
| `run_factors.py` | reproduces every table and the figure (about 20 s) |

Run from the repo root: `pytest factor-models -q`, then `cd factor-models && python run_factors.py`.

## Results (from `run_factors.py`)

![factor study](factor_study.png)

**1. Robust standard errors.** 95% interval coverage for a slope, 1,000 simulations, $T=250$, AR(1) regressor and
AR(1)+ARCH error with common $\rho$:

| rho | classical | White | Newey–West |
|---|---|---|---|
| 0.0 | 0.946 | 0.943 | 0.937 |
| 0.5 | 0.875 | 0.884 | 0.934 |
| 0.8 | 0.678 | 0.660 | 0.879 |

White's correction fixes heteroskedasticity but not serial correlation, so it is no better than classical here.
Newey–West recovers most of the coverage, but at $\rho=0.8$ it is still short of 95% because the default lag is small.

**2. GRS size and power.** $T=120$ months, one factor, 600 simulations per cell, true monthly $\alpha$ of 0 (size) or 0.2% (power):

| N assets | F size | F power | chi² size | chi² power |
|---|---|---|---|---|
| 5 | 0.058 | 0.402 | 0.077 | 0.473 |
| 10 | 0.050 | 0.557 | 0.102 | 0.705 |
| 25 | 0.045 | 0.813 | 0.283 | 0.970 |
| 50 | 0.060 | 0.932 | 0.835 | 1.000 |
| 90 | 0.058 | 0.798 | 1.000 | 1.000 |

The exact $F$ keeps its size at every $N$. The asymptotic $\chi^2$ Wald version over-rejects badly once $N$ is a sizeable fraction
of $T$ (83% at $N=50$ when the null is true), so its "power" is not meaningful there. The $F$ test's power falls at $N=90$ because
estimating the $90\times90$ covariance eats degrees of freedom ($T-N-K=29$).

**3. Fama–MacBeth with estimated betas.** True premium 0.600%/month, $N=50$, betas estimated from $T_1$ months and then used for 600
months of cross-sectional regressions, 300 simulations:

| first-pass $T_1$ | mean estimate | sd across sims |
|---|---|---|
| 24 | 0.527% | 0.171% |
| 60 | 0.561% | 0.191% |
| 120 | 0.577% | 0.185% |
| 600 | 0.595% | 0.188% |

Noisy betas attenuate the premium toward zero (errors-in-variables), and the bias shrinks only as the first pass lengthens. This
is why practitioners use portfolios, rolling betas or the Shanken correction.

## Caveats

- Fama–MacBeth standard errors here take betas as given; they ignore estimation error from the first pass (no Shanken correction),
  so they are too small when betas are estimated.
- Simulated factors and errors are Gaussian and i.i.d. in the GRS study; the exact $F$ distribution relies on that. Heavy tails
  or conditional heteroskedasticity break it, and then robust (GMM) versions are needed.
- The Newey–West lag rule is the textbook default; results at high persistence are sensitive to it.
