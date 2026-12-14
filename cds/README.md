# Credit default swaps and hazard-rate curve bootstrapping

Prices a CDS under a reduced-form (intensity) model and bootstraps a piecewise-constant hazard-rate
curve from quoted par spreads, so that every quote is repriced exactly. Interest rates are
deterministic (a flat continuously compounded rate), which isolates the credit side.

## Model

Default time $\tau$ has intensity $\lambda(t)$, so survival is $Q(t)=\exp\!\big(-\int_0^t\lambda(s)\,ds\big)$.
With discount factor $D(t)=e^{-rt}$, recovery $R$ and quarterly coupon dates $t_i$ ($\Delta=1/4$):

$$\text{Prot}(T)=(1-R)\int_0^T D(s)\,\lambda(s)Q(s)\,ds,\qquad
\text{RPV01}(T)=\sum_i \Delta\,D(t_i)Q(t_i)+\sum_i \tfrac{\Delta}{2}D(t_i)\big(Q(t_{i-1})-Q(t_i)\big),$$

where the second sum is accrual on default. The par spread is $s(T)=\text{Prot}(T)/\text{RPV01}(T)$,
and the protection buyer's value for coupon $c$ is $\text{Prot}-c\cdot\text{RPV01}$ (the upfront
for a standard 100 bp or 500 bp contract). The protection integral is evaluated in closed form on
each constant-hazard interval:

$$\int_a^b \lambda\,e^{-rs}Q(s)\,ds=\frac{\lambda\,Q(a)e^{-ra}}{r+\lambda}\Big(1-e^{-(r+\lambda)(b-a)}\Big).$$

Bootstrapping solves for the hazard on $(T_{i-1},T_i]$ one tenor at a time with a bracketed root
finder, since the par spread is increasing in the newest hazard. A quote that would need a negative
forward hazard (a 3y spread far below the 1y spread) is rejected rather than silently clipped.

The *credit triangle* $\lambda\approx s/(1-R)$ is exact for a flat curve in continuous time. For a
term structure it gives the *average* hazard to maturity, not the forward hazard, which is why the
forward hazards below rise faster than $s/(1-R)$ on an upward-sloping curve.

## Files

| File | Purpose |
|---|---|
| `cds.py` | `HazardCurve`, risky annuity, protection leg, par spread, upfront, bootstrap, CS01 |
| `test_cds.py` | 11 tests: survival algebra, every quote repriced to 1e-12, known hazards recovered, credit triangle, protection leg vs numerical quadrature, recovery monotonicity, arbitrage rejection, signs of upfront and CS01 |
| `run_cds.py` | reproduces every table and the figure below |

Run: `pip install -r ../requirements.txt && python run_cds.py`, tests with `pytest cds -q` from the repo root.

## Study (synthetic quotes)

Quotes are illustrative, not market data: par spreads of 60/90/120/140/160 bp at 1/3/5/7/10 years,
$r=3\%$, $R=40\%$.

| Tenor | Par spread (bp) | Forward hazard | Credit triangle | Q(T) | Repriced (bp) |
|---|---|---|---|---|---|
| 1y | 60.0 | 0.9963% | 1.0000% | 0.9901 | 60.0000 |
| 3y | 90.0 | 1.7608% | 1.5000% | 0.9558 | 90.0000 |
| 5y | 120.0 | 2.8424% | 2.0000% | 0.9030 | 120.0000 |
| 7y | 140.0 | 3.3396% | 2.3333% | 0.8447 | 140.0000 |
| 10y | 160.0 | 3.7138% | 2.6667% | 0.7556 | 160.0000 |

5-year contract (buyer pays, percent of notional):

- 100 bp coupon: upfront +0.8891%. The quote is 120 bp, so the buyer compensates the seller.
- 500 bp coupon: upfront -16.8928%. The buyer is paid for the excess coupon.
- Risky annuity 4.4455 against a riskless 4.6257, so default risk shortens the coupon stream by about 4%.
- CS01 of a 100 bp contract, re-bootstrapping after a 1 bp parallel move: 0.000441 of notional.

### Recovery assumption

The same spreads imply very different default probabilities depending on the assumed recovery:

| Recovery | 1y hazard | 5y fwd hazard | 10y fwd hazard | Q(10y) |
|---|---|---|---|---|
| 20% | 0.747% | 2.123% | 2.754% | 0.8117 |
| 40% | 0.996% | 2.842% | 3.714% | 0.7556 |
| 60% | 1.494% | 4.299% | 5.710% | 0.6526 |

Spreads pin down only the product of default probability and loss given default, so the ten-year
survival probability moves from 81% to 65% across plausible recoveries. Recovery is an
input, not something the CDS curve identifies.

![Hazard curve and survival](cds_curve.png)

## Limitations

Flat deterministic rates, no IMM date schedule or day-count conventions, no recovery-rate
uncertainty, and no counterparty risk. These are the natural next steps (see the roadmap).
