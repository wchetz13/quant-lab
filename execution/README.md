# Optimal execution (Almgren–Chriss)

A large order cannot be sold at the quoted price: trading fast moves the market against you, trading slowly leaves you
exposed to price risk. Almgren and Chriss (2001) formalise this as a mean–variance problem with a closed-form
solution. This folder implements it, checks the closed form against a numerical optimiser and a Monte Carlo
simulation, and draws the efficient frontier of execution strategies.

## Model

Sell $X$ shares over horizon $T$ in $N$ intervals of length $\tau = T/N$. Let $x_k$ be the shares still held after interval $k$
($x_0 = X$, $x_N = 0$) and $n_k = x_{k-1} - x_k$ the shares sold in interval $k$. Prices follow

$$
S_k = S_{k-1} + \sigma\sqrt\tau\,\xi_k - \gamma\, n_k, \qquad \xi_k \sim N(0,1),
$$

where $\gamma$ is the **permanent** impact per share, and interval $k$ executes at the **temporary**-impacted price

$$
\tilde S_k = S_{k-1} - \varepsilon\,\mathrm{sgn}(n_k) - \frac{\eta}{\tau} n_k .
$$

The implementation shortfall is $XS_0 - \sum_k n_k \tilde S_k$ with mean and variance

$$
E = \tfrac12\gamma X^2 + \varepsilon\sum_k |n_k| + \frac{\tilde\eta}{\tau}\sum_k n_k^2, \qquad
V = \sigma^2\tau\sum_{k=1}^{N} x_k^2, \qquad \tilde\eta = \eta - \tfrac12\gamma\tau .
$$

The trader minimises $E + \lambda V$ with risk aversion $\lambda$. The solution is

$$
x_j = X\,\frac{\sinh\big(\kappa (T - t_j)\big)}{\sinh(\kappa T)}, \qquad
\cosh(\kappa\tau) = 1 + \frac{\lambda\sigma^2\tau^2}{2\tilde\eta},
$$

so holdings decay exponentially with half-life $\ln 2/\kappa$. At $\lambda = 0$ the schedule is the straight line **TWAP**;
as $\lambda$ grows, selling is front-loaded. The permanent impact term $\tfrac12\gamma X^2$ does not depend on the
schedule, so it shifts $E$ but not the optimal path.

## Contents

| File | What it does |
|---|---|
| `execution.py` | `Market` parameters, exact discrete $\kappa$, closed-form holdings, $E$, $V$, frontier, a numerical solver with power-law temporary impact, and a shortfall simulator |
| `test_execution.py` | Boundary conditions, TWAP limit, front-loading, closed form vs SLSQP, perturbation optimality, Monte Carlo moments vs formulas |
| `run_execution.py` | Reproduces the tables and `execution.png` below |

Run `pip install -r ../requirements.txt`, then `pytest -q` and `python run_execution.py` from this folder.

## Results

Parameters follow the illustrative example of the original paper: $X = 10^6$ shares, $T = 5$ days, $N = 50$, $S_0 = 50$,
$\sigma = 0.95$, $\gamma = 2.5\times10^{-7}$, $\eta = 2.5\times10^{-6}$, $\varepsilon = 0.0625$. This is **synthetic** model
output, not market data. "sim" columns are Monte Carlo averages over 200,000 paths (seed 11).

| $\lambda$ | half-life (days) | first-slice share | $E$ (\$) | sd (\$) | $E+\lambda V$ at $\lambda=2\!\times\!10^{-6}$ (\$) | sim mean (\$) | sim sd (\$) | 95% cost-at-risk (\$) |
|---|---|---|---|---|---|---|---|---|
| TWAP (0) | ∞ | 2.0% | 685,000 | 1,208,032 | 3,603,685 | 682,166 | 1,212,155 | 2,678,770 |
| 2e-7 | 2.57 | 3.0% | 711,535 | 1,082,337 | 3,054,443 | 709,197 | 1,085,769 | 2,499,938 |
| 2e-6 | 0.81 | 8.2% | 1,250,054 | 696,029 | 2,218,968 | 1,249,176 | 697,143 | 2,399,716 |
| 2e-5 | 0.26 | 23.6% | 3,507,868 | 356,254 | 3,761,702 | 3,507,587 | 356,659 | 4,095,222 |

![Almgren-Chriss execution](execution.png)

What the numbers show:

- **The frontier is a real trade-off.** Moving from TWAP to $\lambda = 2\times10^{-6}$ nearly doubles expected cost
  (\$0.69M to \$1.25M) but cuts the standard deviation from \$1.21M to \$0.70M. At that $\lambda$ the schedule has the lowest
  objective of the four, as it must at its own risk aversion; the table's objective column is evaluated at $\lambda = 2\times10^{-6}$.
- **Simulation agrees with the formulas.** Simulated means and standard deviations match $E$ and $\sqrt V$ to within Monte
  Carlo error (the tests check this at 4 standard errors for the mean and 2% for the variance).
- **The tail matters.** The 95% cost-at-risk is lowest at the intermediate $\lambda$, not at TWAP or at the most
  aggressive schedule: too slow is exposed to risk, too fast pays too much impact.
- **Closed form vs numeric.** For $N = 25$ and $\lambda = 2\times10^{-6}$ the SLSQP minimiser and the closed form agree to
  $4\times10^{-8}\,X$ in holdings.
- **Impact shape changes the schedule.** With the temporary cost exponent $1+p$ instead of 2, at $N=25$ and
  $\lambda = 2\times10^{-6}$ the first slice is 15.7% of the order for $p = 1$ (linear, closed form), 4.0% for $p = 2$ and 99.0% for
  $p = 0.5$. When impact is less convex than linear, dumping the order in one slice is cheap and the solver does exactly that;
  with strongly convex impact, equal slices win. The $p \ne 1$ cases use the numerical solver only; their cost scale is not
  calibrated to the linear model, so read them as a qualitative comparison.

## Limitations

Arithmetic price dynamics, constant volatility and liquidity, and a static schedule fixed at time 0. Adaptive strategies,
stochastic liquidity and decay of temporary impact (Obizhaeva–Wang, Gatheral) are not modelled.

## Reference

R. Almgren and N. Chriss, "Optimal execution of portfolio transactions", *Journal of Risk* 3(2), 5–39 (2001).
