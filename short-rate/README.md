# Short-rate models: Vasicek and CIR

Two affine short-rate models with closed-form zero-coupon bond prices, exact simulation,
closed-form bond options and exact-likelihood estimation. The tests check every formula against
a Monte Carlo of the same model, and the study quantifies what goes wrong when the simulation is
done naively.

## Models

$$\text{Vasicek: } dr = \kappa(\theta-r)\,dt + \sigma\,dW \qquad\qquad
\text{CIR: } dr = \kappa(\theta-r)\,dt + \sigma\sqrt{r}\,dW$$

Both give $P(t,T)=A(\tau)\,e^{-B(\tau)r_t}$ with $\tau=T-t$.

* Vasicek: $B=\frac{1-e^{-\kappa\tau}}{\kappa}$, $\ln A=(\theta-\tfrac{\sigma^2}{2\kappa^2})(B-\tau)-\tfrac{\sigma^2B^2}{4\kappa}$.
  Rates are Gaussian, so they can be negative.
* CIR: with $\gamma=\sqrt{\kappa^2+2\sigma^2}$,
  $B=\frac{2(e^{\gamma\tau}-1)}{(\gamma+\kappa)(e^{\gamma\tau}-1)+2\gamma}$ and
  $A=\Big[\frac{2\gamma e^{(\kappa+\gamma)\tau/2}}{(\gamma+\kappa)(e^{\gamma\tau}-1)+2\gamma}\Big]^{2\kappa\theta/\sigma^2}$.
  Rates stay non-negative, and never touch zero iff the Feller condition $2\kappa\theta\ge\sigma^2$ holds.

**Options on bonds.** Vasicek uses Jamshidian's Black-type formula; CIR uses the non-central
chi-square formula of Cox, Ingersoll and Ross (1985). Puts follow from put-call parity.

**Simulation.** Vasicek has a Gaussian transition and CIR has $r_{t+\Delta}=c\,\chi'^2_{d}(\lambda)$ with
$c=\frac{\sigma^2(1-e^{-\kappa\Delta})}{4\kappa}$, $d=\frac{4\kappa\theta}{\sigma^2}$,
$\lambda=r_te^{-\kappa\Delta}/c$, so both can be stepped exactly. An Euler full-truncation scheme
(Lord, Koekkoek, van Dijk 2010) is included for comparison.

**Estimation.** Vasicek: the exact conditional MLE is OLS on an AR(1). CIR: Nelder-Mead on the exact
non-central chi-square likelihood, started from the AR(1) moment fit.

## Files

| File | Purpose |
|---|---|
| `short_rate.py` | `Vasicek` and `CIR` classes (bond price, yield, bond option, simulation), `mc_bond_price`, `fit_vasicek`, `fit_cir` |
| `test_short_rate.py` | 23 tests: zero-vol limit equals deterministic discounting, Monte Carlo bond prices and bond options within 4 s.e. of the closed forms, simulated moments, put-call parity, strike limits, Euler converges to exact, estimator recovery, input validation |
| `run_short_rate.py` | reproduces every number and the figure below (about 45 s) |

Run: `pip install -r ../requirements.txt && python run_short_rate.py`; tests with `pytest short-rate -q` from the repo root.

## Results (synthetic, all from `run_short_rate.py`)

Parameters: Vasicek $\kappa=0.5,\theta=5\%,\sigma=2\%$; CIR $\kappa=0.5,\theta=5\%,\sigma=10\%$ (Feller ratio 5); $r_0=3\%$.

![Yield curves, sample paths and Euler bias](short_rate.png)

### Closed form vs Monte Carlo (5y zero, 200k exact paths, 250 steps, trapezoid integral)

| Model | Closed form | Monte Carlo (s.e.) |
|---|---|---|
| Vasicek | 0.80943 | 0.80932 (0.00011) |
| CIR | 0.80940 | 0.80933 (0.00011) |

One-year options on the 5y zero, strike 0.85: Vasicek call 0.00420 / put 0.01618; CIR call 0.00301 / put 0.01501.
At the same short-rate level the two models give nearly the same yield curve, but the option prices
differ by about 30% because the volatility structure differs (constant vs proportional to $\sqrt r$).

### Euler discretisation when the Feller condition fails

CIR with $\kappa=0.3,\theta=4\%,\sigma=60\%$ (Feller ratio 0.067), closed-form 5y price 0.88470, 400k paths:

| Euler steps/yr | Price | Bias (bp of par) | Grid points with $r\le0$ |
|---|---|---|---|
| 2 | 1.00183 | +1171 (s.e. 6.1) | 55% |
| 4 | 0.94988 | +652 (4.3) | 59% |
| 12 | 0.90444 | +197 (3.3) | 57% |
| 52 | 0.88837 | +37 (3.0) | 52% |
| 250 | 0.88553 | +8 (2.9) | 47% |

Exact scheme at only 4 steps per year: 0.88525 (+5.6 bp, s.e. 2.9), i.e. within two standard errors
of the closed form (the residual includes the trapezoid integration error). Truncation makes Euler
rates sit at zero too often, so bonds are over-priced; the exact scheme removes the problem
at a fraction of the cost.

### Estimation from 50 years of monthly data (200 replications)

| Model | Parameter | Truth | Mean estimate | s.d. |
|---|---|---|---|---|
| Vasicek | $\kappa$ | 0.500 | 0.566 | 0.156 |
| Vasicek | $\theta$ | 0.050 | 0.050 | 0.0055 |
| Vasicek | $\sigma$ | 0.020 | 0.020 | 0.0006 |
| CIR | $\kappa$ | 0.500 | 0.586 | 0.189 |
| CIR | $\theta$ | 0.050 | 0.051 | 0.0065 |
| CIR | $\sigma$ | 0.100 | 0.100 | 0.0030 |

$\sigma$ is pinned down by the quadratic variation, but the speed of mean reversion is hard to
estimate even with 50 years of data: it is biased upward and has a relative standard error of about 30%.
This is the well-known weak identification of $\kappa$ (the process is observed over too few mean-reversion
cycles), and it matters because $\kappa$ drives the long end of the model yield curve.

## Limitations

* The models are time-homogeneous with three parameters, so they cannot fit an observed curve exactly (Hull-White extends Vasicek with a time-dependent $\theta(t)$; planned).
* All data are simulated; no claims are made about any real market.
