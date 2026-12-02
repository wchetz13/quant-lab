# American options: Longstaff–Schwartz Monte Carlo and duality bounds

The holder of an American option can exercise at any time, so pricing one is an optimal stopping problem:

$$
V_0 = \sup_{\tau} \; \mathbb{E}\left[e^{-r\tau}\,h(S_\tau)\right]
$$

At each date the holder should exercise when the payoff $h(S_t)$ exceeds the **continuation
value**, which is the expected discounted value of waiting. Trees and PDE grids compute that
expectation directly, but they scale badly with the number of underlyings. Longstaff and
Schwartz (2001) estimate it from simulation instead.

## Method

`lsm.py`:

1. Simulates GBM paths at the exercise dates, using antithetic pairs.
2. Steps backward in time. At each date it regresses realised discounted cash flows on weighted
   Laguerre polynomials of $S_t/K$.
   - It fits only in-the-money paths. Those are the only paths where the exercise decision
     matters, and fitting there puts the basis where the exercise boundary is.
3. Prices on a **fresh** set of paths, following the fitted exercise rule.

Step 3 matters because the two choices bias the estimate in opposite directions:

- **Reusing the fitting paths** lets the regression see the future it is graded on, which
  biases the price upward.
- **Fresh paths** make the estimate a genuine **lower bound**, because any estimated policy is
  at best optimal and usually slightly worse.

`binomial_price` is the benchmark: a vectorised Cox–Ross–Rubinstein tree. It prices American
(exercise at every node), European, or Bermudan contracts. Bermudan means exercise only on $k$
fixed dates, which is the contract LSM actually prices.

## Results

The setup is a put with $K = 40$ and $r = 6\%$, exercisable 50 times a year. The trees use
2,000 steps per year. LSM uses 100,000 paths, a cubic Laguerre basis (four terms, as in the paper) and seed 1.

| $S_0$ | $\sigma$ | $T$ | European | Bermudan tree | Published (L&S Table 1) | LSM (± 1 s.e.) | American tree |
|---|---|---|---|---|---|---|---|
| 36 | 20% | 1 | 3.844 | 4.478 | 4.478 | 4.479 ± 0.006 | 4.487 |
| 36 | 40% | 1 | 6.711 | 7.101 | 7.101 | 7.107 ± 0.008 | 7.109 |
| 40 | 20% | 2 | 2.356 | 2.885 | 2.885 | 2.861 ± 0.007 | 2.890 |
| 44 | 20% | 1 | 1.017 | 1.110 | 1.110 | 1.108 ± 0.006 | 1.113 |

- **Benchmark check:** the Bermudan tree reproduces the paper's finite-difference values to
  three decimals.
- **Exercise premium:** the right to exercise early is worth up to 0.63, or about 16% of the
  European price.
- **Bermudan vs. American:** restricting exercise to 50 dates a year costs less than a cent.

### Where the lower bound bites

The two-year case comes in low because a cubic basis can't trace the exercise boundary well
over a long horizon. The estimate gets tighter as the basis grows and with more fitting paths.
Over 100 exercise dates against the Bermudan tree value of 2.885, the results are:

| Laguerre terms | 100k paths | 400k paths |
|---|---|---|
| 4 (cubic, default) | 2.861 (−3.6 s.e.) | 2.878 (−2.1 s.e.) |
| 5 | 2.864 (−3.1 s.e.) | 2.881 (−1.1 s.e.) |
| 6 | 2.867 (−2.8 s.e.) | 2.882 (−0.6 s.e.) |

## Upper bound by duality

LSM only gives a lower bound, so on its own it can't say how good the fitted policy is.
`duality.py` adds the matching upper bound from Andersen and Broadie (2004). For any martingale
$M$ with $M_0 = 0$ (Rogers 2002; Haugh and Kogan 2004),

$$
V_0 \le \mathbb{E}\left[\max_k \left(Z_k - M_k\right)\right], \qquad Z_k = e^{-rt_k} h(S_{t_k}),
$$

with equality when $M$ is the martingale part of the true value process. Andersen and Broadie
build $M$ from the LSM policy itself. Let $L_k$ be the discounted value of following the policy
from date $k$. Then

$$
M_k - M_{k-1} = L_k - \mathbb{E}_{k-1}[L_k].
$$

Each conditional expectation is estimated with a small nested simulation (inner paths) from that
outer path's current price. If the policy were optimal, $M$ would be exact and the gap between
the bounds would be zero. The gap therefore measures how far the policy is from optimal, plus
inner-simulation noise, which can only widen it.

One implementation detail matters. The first increment needs $\mathbb{E}_0[L_1]$, a single number
shared by every outer path, so its error shifts the whole upper bound instead of averaging out.
An early version estimated it from 10,000 nested paths and produced upper bounds *below* the true
price. It now reuses the 100,000-path lower-bound estimate, and its standard error is included in
the upper bound's.

### Results

The same puts as above, Bermudan with 10 exercise dates a year, from `python run_duality.py`.
The upper bound uses 2,000 outer paths, 500 inner paths and the same cubic policy as the lower
bound. The tree uses 200 steps per exercise date.

| $S_0$ | $\sigma$ | $T$ | Bermudan tree | LSM lower (± s.e.) | Dual upper (± s.e.) | Gap | 95% interval |
|---|---|---|---|---|---|---|---|
| 36 | 20% | 1 | 4.4428 | 4.4317 ± 0.0061 | 4.4499 ± 0.0062 | 0.0183 | [4.420, 4.462] |
| 36 | 40% | 1 | 7.0710 | 7.0617 ± 0.0086 | 7.0956 ± 0.0088 | 0.0338 | [7.045, 7.113] |
| 40 | 20% | 2 | 2.8635 | 2.8639 ± 0.0067 | 2.8810 ± 0.0068 | 0.0171 | [2.851, 2.894] |
| 44 | 20% | 1 | 1.0987 | 1.1014 ± 0.0056 | 1.1063 ± 0.0057 | 0.0049 | [1.090, 1.117] |

The 95% interval $[\text{lower} - 1.96\,\text{s.e.}, \text{upper} + 1.96\,\text{s.e.}]$ contains
the tree price in every case. Both bounds share the date-0 estimate, so its noise cancels in the
gap, which is measured more precisely than either bound.

The gap shrinks as the inner simulation and the basis grow. For $S_0 = 40$, $T = 2$ with 20
exercise dates and 1,000 outer paths:

| Laguerre terms | inner 100 | inner 500 | inner 2,000 |
|---|---|---|---|
| 2 | 0.1073 | 0.0421 | 0.0262 |
| 4 | 0.0684 | 0.0163 | 0.0062 |
| 6 | 0.0618 | 0.0161 | 0.0054 |

- **Inner paths** dominate. With 100 inner paths the noise in each $\mathbb{E}_{k-1}[L_k]$ adds
  several cents to the bound, whatever the basis.
- **Basis size** matters once the inner noise is small. A linear basis (2 terms) leaves a 2.6-cent
  gap even with 2,000 inner paths, while the cubic basis gets to 0.6 cents.

## Tests

`test_lsm.py` checks:

- **Published benchmarks:** the Bermudan tree matches all four of the paper's values.
- **Lower bound:** LSM never beats the Bermudan value beyond noise, and lands within four cents
  of it.
- **Black–Scholes convergence:** the European tree converges to Black–Scholes.
- **Duality (`test_duality.py`):** the 95% interval contains the Bermudan tree price, more inner paths lower the upper bound, a never-exercise policy still gives a valid but much looser bound, and integer spot prices are handled.
- **No-arbitrage results:**
  - An American put is worth more than a European put and at least its intrinsic value.
  - Merton's theorem: an American call on a non-dividend stock is never exercised early, so
    it equals the European call exactly. With a dividend yield, early exercise becomes
    valuable.
  - A deep in-the-money put is exercised immediately.

## References

- Longstaff, F., Schwartz, E. (2001). Valuing American options by simulation: a simple least-squares approach. *Review of Financial Studies* 14(1).
- Andersen, L., Broadie, M. (2004). Primal-dual simulation algorithm for pricing multidimensional American options. *Management Science* 50(9).
- Rogers, L. C. G. (2002). Monte Carlo valuation of American options. *Mathematical Finance* 12(3).
- Haugh, M., Kogan, L. (2004). Pricing American options: a duality approach. *Operations Research* 52(2).
- Cox, J., Ross, S., Rubinstein, M. (1979). Option pricing: a simplified approach. *Journal of Financial Economics* 7(3).
- Merton, R. (1973). Theory of rational option pricing. *Bell Journal of Economics and Management Science* 4(1).
