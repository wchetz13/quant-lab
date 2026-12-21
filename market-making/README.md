# Market making: Avellaneda–Stoikov

A dealer quotes a bid and an ask around a mid price and earns the spread, but every fill moves its
inventory and exposes it to the price. This project implements the Avellaneda–Stoikov (2008)
closed-form quotes and simulates them against a naive symmetric quoter.

## Model

Mid price $dS_t=\sigma\,dW_t$. Orders hit a quote at distance $\delta$ from the mid with Poisson
intensity $\lambda(\delta)=Ae^{-k\delta}$. The dealer maximises CARA utility of terminal wealth
$W_T+q_TS_T$ with risk aversion $\gamma$. With $\tau=T-t$ and inventory $q$:

$$r(s,q,t)=s-q\,\gamma\sigma^2\tau,\qquad
\delta^a+\delta^b=\gamma\sigma^2\tau+\frac{2}{\gamma}\ln\!\left(1+\frac{\gamma}{k}\right)$$

Quotes are placed symmetrically around the reservation price $r$, so a long dealer shifts both
quotes down (sells more readily, buys less). As $\gamma\to0$ the spread tends to the risk-neutral
$2/k$.

## Files

| File | Purpose |
|---|---|
| `avellaneda_stoikov.py` | reservation price, optimal spread, quotes, vectorised Monte Carlo simulator for both strategies |
| `test_avellaneda_stoikov.py` | 9 tests: flat-inventory reservation price, inventory skew, $\gamma\to0$ spread limit, terminal spread, quote centring, reproducibility, wealth accounting identity with a frozen price, inventory/PnL risk reduction, input validation |
| `run_market_making.py` | reproduces the table and figure below |

Run: `pip install -r ../requirements.txt && python run_market_making.py` (about 5 seconds); tests
with `pytest market-making -q` from the repo root.

## Study (simulated, seed 42)

$\sigma=2,\ A=140,\ k=1.5,\ T=1,\ S_0=100$; 8000 paths, 1000 steps. Fills are Bernoulli per step
with probability $1-e^{-\lambda\,dt}$. For each $\gamma$ the symmetric quoter uses a constant spread
equal to the A–S strategy's average spread, so the comparison isolates the effect of skewing quotes
by inventory.

| gamma | strategy | avg spread | mean PnL | std PnL | std inventory | mean max abs inv | fills |
|---|---|---|---|---|---|---|---|
| 0.01 | A-S | 1.349 | 66.67 | 10.14 | 5.90 | 8.1 | 100 |
| 0.01 | symmetric | 1.349 | 67.02 | 15.27 | 9.75 | 11.7 | 99 |
| 0.1 | A-S | 1.491 | 62.52 | 7.13 | 3.32 | 4.6 | 95 |
| 0.1 | symmetric | 1.491 | 66.77 | 14.96 | 9.31 | 11.2 | 89 |
| 0.5 | A-S | 2.152 | 45.43 | 5.77 | 2.27 | 3.0 | 77 |
| 0.5 | symmetric | 2.152 | 59.33 | 12.94 | 7.29 | 8.7 | 55 |
| 1.0 | A-S | 3.024 | 29.17 | 4.55 | 1.95 | 2.5 | 55 |
| 1.0 | symmetric | 3.024 | 43.69 | 10.94 | 5.28 | 6.2 | 29 |
| 2.0 | A-S | 4.851 | 14.86 | 3.06 | 1.68 | 2.1 | 33 |
| 2.0 | symmetric | 4.851 | 17.77 | 7.60 | 2.68 | 2.9 | 7 |

![Terminal inventory and PnL trade-off](market_making.png)

Findings:

- At the same average spread, inventory-skewed quotes cut PnL standard deviation by roughly half
  (e.g. 7.13 vs 14.96 at $\gamma=0.1$) for a small loss in mean PnL (62.5 vs 66.8).
- Larger $\gamma$ widens the spread, which reduces fills and mean PnL but also risk: this is the
  expected utility trade-off, not a free lunch.
- The symmetric quoter's mean PnL is higher at moderate $\gamma$ partly because it takes on more
  inventory risk; it is compensated only by the zero-drift mid price, so the comparison is
  mean–variance, not dominance.

## Caveats

The mid is a driftless Brownian motion and order flow is independent of the price (no adverse
selection, no queue position, no fees, unlimited inventory). The A–S solution is an asymptotic
approximation in $q$. Real market making is dominated by exactly those frictions.

Reference: Avellaneda & Stoikov, *High-frequency trading in a limit order book*, Quantitative
Finance 8(3), 2008.
