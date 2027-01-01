# Counterparty exposure and CVA under Hull–White

Exposure simulation for interest-rate swaps, with netting, variation-margin collateral and unilateral
credit valuation adjustment (CVA). The simulator is exact (no time-stepping error) and the expected
exposure is checked against closed-form swaption prices.

## Model

One-factor Hull–White, fitted to a flat curve $P(0,t)=e^{-r_0 t}$:

$$r_t = x_t + \alpha(t),\qquad dx_t = -a\,x_t\,dt + \sigma\,dW_t,\qquad x_0 = 0.$$

Bond prices are affine in the state, with $B(t,T)=(1-e^{-a(T-t)})/a$:

$$P(t,T) = \frac{P(0,T)}{P(0,t)}\exp\!\Big(-B\,x_t - B\,[\alpha(t)-f(0,t)] - B^2\,\tfrac{\sigma^2}{4a}(1-e^{-2at})\Big).$$

Paths use the exact joint Gaussian law of $(x_t,\int x\,ds)$ per step, so the stochastic discount
factor $D(0,t)=e^{-\int_0^t r}$ is also exact. Tests confirm $\mathbb E[D(0,t)]=P(0,t)$ and that
$D(0,t)P(t,T)$ is a martingale.

**Swap value.** For a payer swap (pays fixed $K$, $\tau=1/4$), with the current floating rate fixed at the
last reset $T_p$ and next payment $T_n$:

$$V_t = \frac{P(t,T_n)}{P(T_p,T_n)} - P(t,T_N) - K\tau\sum_{T_j>t}P(t,T_j).$$

**Exposure.** $\mathrm{EE}(t)=\mathbb E[V_t^+]$, $\mathrm{PFE}_q(t)$ the $q$-quantile of $V_t^+$,
$\mathrm{ENE}(t)=\mathbb E[V_t^-]$; the discounted EE is $\mathbb E[D(0,t)V_t^+]$.

**Independent check.** At a reset date $t$, $V_t = 1-\sum_k c_k P(t,T_k)$ is a put on a coupon bond, so
$\mathbb E[D(0,t)V_t^+]$ is the price of a European payer swaption expiring at $t$. Jamshidian's trick
(the payoff is monotone in $x_t$, so it splits into zero-coupon bond puts struck at the critical
state $x^*$) prices it exactly. This validates the whole pipeline (simulation, discounting, swap
valuation) against a formula that shares no code with it.

**CVA.** With flat hazard $\lambda$, survival $Q(t)=e^{-\lambda t}$, recovery $R$, independent of rates:

$$\mathrm{CVA}=(1-R)\sum_i \tfrac12\big(\mathrm{DEE}_{i-1}+\mathrm{DEE}_i\big)\,\big(Q_{i-1}-Q_i\big).$$

**Collateral.** Symmetric CSA with threshold $H$: collateral held at $t$ is computed from the value one margin
period of risk (MPoR) earlier, $C_t=(V_{t-\delta}-H)^+-(-V_{t-\delta}-H)^+$, and residual exposure is
$(V_t-C_t)^+$. Because the call lags, collateral can exceed the current value (over-posting), so
collateralised exposure is not pointwise below the uncollateralised one.

## Files

| File | Purpose |
|---|---|
| `hull_white.py` | bond prices, exact simulation of $(x,D)$, zero-coupon bond options, Jamshidian swaption |
| `exposure.py` | swap valuation on paths, EE/PFE/ENE, collateral with MPoR, CVA, analytic EE at reset dates |
| `test_exposure.py` | 14 tests: curve repricing, martingale property, state variance, put-call parity, MC EE vs Jamshidian (payer and receiver), netting, collateral orderings, CVA limits |
| `run_xva.py` | reproduces every table and the figure below |

Run: `pip install -r ../requirements.txt && python run_xva.py` (well under a minute), tests with
`pytest xva -q` from the repo root.

## Study ($a=0.10$, $\sigma=1\%$, $r_0=3\%$, 5y quarterly swaps, monthly grid, 100,000 paths, seed 7)

The 5y par swap rate on this curve is 3.0113%. Hazard rate 2%, recovery 40%. Exposures are in basis points of notional.

![Exposure profiles](exposure_profiles.png)

### Monte Carlo against the Jamshidian swaption price

| t (y) | MC DEE (bp) | Jamshidian (bp) | MC s.e. (bp) |
|---|---|---|---|
| 0.25 | 69.89 | 69.55 | 0.32 |
| 1.25 | 120.02 | 120.38 | 0.54 |
| 2.25 | 116.48 | 116.49 | 0.52 |
| 3.25 | 87.95 | 87.89 | 0.39 |
| 4.25 | 42.87 | 42.62 | 0.19 |

Over all 19 reset dates the largest gap is 0.70 bp, consistent with Monte Carlo noise (standard error about 0.2-0.5 bp).
The undiscounted EE of the par payer peaks at 137.9 bp near 1.9y (the usual hump: rate
uncertainty grows with time while the remaining life shrinks); the 97.5% PFE peaks at 657 bp.

### CVA, netting and collateral

| Netting set / CSA | avg EE (bp) | peak EE (bp) | CVA (bp) |
|---|---|---|---|
| payer 5y (par), uncollateralised | 93.9 | 137.9 | 5.04 |
| receiver 5y (par), uncollateralised | 90.2 | 133.8 | 5.04 |
| payer 5y + receiver 3y (2.8%), no netting (sum) | 114.5 | 187.2 | 6.22 |
| payer 5y + receiver 3y, netted | 56.8 | 112.8 | 2.94 |
| netted, CSA H=0, MPoR 1m | 15.5 | 23.2 | 0.84 |
| netted, CSA H=0, MPoR 3m | 28.1 | 37.9 | 1.53 |
| netted, CSA H=50bp, MPoR 1m | 20.3 | 31.8 | 1.07 |

- Netting roughly halves CVA (6.22 to 2.94 bp) because the receiver leg offsets the payer wherever both are in the money.
- Daily-margined CSAs still leave exposure: lengthening the MPoR from 1 to 3 months nearly doubles CVA (0.84 to 1.53 bp), and a 50 bp threshold adds about a quarter. The residual is the "gap risk" of the rate move during the MPoR.
- In a flat-curve Hull–White model, payer and receiver exposures at the par rate are mirror images, so
  their CVA is equal. The asymmetry seen in practice comes from curve shape, credit–rate dependence
  and funding, none of which are modelled here.

### Limitations

Credit is independent of rates (no wrong-way risk), CVA is unilateral, the curve is flat and
single-curve, and the MPoR is a whole number of monthly grid steps (1 and 3 months here, versus 10
business days for a typical margined CSA). Cash flows paid inside an MPoR are not netted against collateral.
Parameters $a,\sigma$ are illustrative, not calibrated to swaption quotes.
