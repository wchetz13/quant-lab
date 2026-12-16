# One-factor copula credit portfolio models

Portfolio credit loss under the one-factor Gaussian copula (Vasicek) and a Student-t copula:
exact finite-pool loss distribution by quadrature, the closed-form large-homogeneous-pool (LHP)
limit, Monte Carlo, CDO tranche expected losses, and Gaussian **base correlations** implied from
tranche prices.

## Model

Each obligor has a latent variable and defaults if it falls below the threshold that matches its
marginal default probability $p$:

$$A_i=\sqrt\rho\,M+\sqrt{1-\rho}\,\varepsilon_i,\qquad \text{default if } A_i<\Phi^{-1}(p),$$

with $M,\varepsilon_i$ iid $N(0,1)$. Given $M$, defaults are independent with probability
$p(M)=\Phi\!\big(\tfrac{\Phi^{-1}(p)-\sqrt\rho M}{\sqrt{1-\rho}}\big)$. As the pool grows the default fraction
converges to $p(M)$, which gives Vasicek's distribution

$$\mathbb P(L\le x)=\Phi\!\Big(\frac{\sqrt{1-\rho}\,\Phi^{-1}(x)-\Phi^{-1}(p)}{\sqrt\rho}\Big).$$

The **t copula** multiplies the latent variable by a common $\sqrt W$ with $W=\nu/\chi^2_\nu$ and uses
the threshold $t_\nu^{-1}(p)$. Marginal default probabilities are unchanged but defaults cluster:
the lower tail dependence is $\lambda=2\,t_{\nu+1}\big(-\sqrt{(\nu+1)(1-\rho)/(1+\rho)}\big)>0$,
whereas the Gaussian copula has $\lambda=0$.

A tranche $[a,d]$ loses $\big(\min(\max(\ell,a),d)-a\big)/(d-a)$ of its notional, where $\ell=\text{LGD}\cdot L$.
Because $\mathbb E[\min(\ell,K)]$ is strictly decreasing in $\rho$, a tranche expected loss maps to
a unique **base correlation** $\rho_d$: the correlation at which the equity tranche $[0,d]$ is worth
what the market implies, bootstrapped from tranche to tranche.

## Files

| File | Purpose |
|---|---|
| `credit_copula.py` | conditional PD, LHP CDF/quantile/capped loss, exact finite pool pmf, Gaussian and t simulation, tranches, base correlation, t tail dependence |
| `test_credit_copula.py` | 17 tests: LHP quantile/CDF inversion and mean, binomial limit at $\rho=0$, pmf mean and variance against the pairwise joint-default formula, convergence to LHP, MC against exact pmf, t to Gaussian as $\nu\to\infty$, tranche EL sums to portfolio EL, correlation direction, base correlation round trip |
| `run_credit_copula.py` | reproduces every table and the figure |

Run: `pip install -r ../requirements.txt && python run_credit_copula.py`, tests with `pytest credit-copula -q`
from the repo root.

## Results ($p=5\%$, $\rho=0.30$, LGD $=60\%$, t with $\nu=4$; 2M Monte Carlo draws, seeds fixed)

![credit copula](credit_copula.png)

### The large-pool limit is accurate from a few hundred names

99.9% quantile of the default fraction:

| n | exact finite pool | LHP |
|---|---|---|
| 25 | 0.5600 | 0.5227 |
| 100 | 0.5400 | 0.5227 |
| 500 | 0.5260 | 0.5227 |
| 2000 | 0.5235 | 0.5227 |

### Same marginals, same correlation, very different tails

| q | Gaussian | t copula |
|---|---|---|
| 0.5 | 0.0246 | 0.0092 |
| 0.9 | 0.1296 | 0.1525 |
| 0.99 | 0.3295 | 0.4845 |
| 0.999 | 0.5245 | 0.7373 |
| mean | 0.0499 | 0.0500 |

Both models price the same average default rate, but the t copula puts more mass on "almost no
defaults" and on catastrophic years. Its lower tail dependence is 0.162 versus 0 for the Gaussian.

### Tranche expected loss and the base correlation skew

| Tranche | Gaussian (quadrature) | Gaussian (MC) | t copula (MC) | t-implied Gaussian base corr |
|---|---|---|---|---|
| 0%-3% | 54.11% | 54.07% | 39.35% | 0.508 |
| 3%-7% | 19.58% | 19.53% | 18.22% | 0.499 |
| 7%-10% | 8.78% | 8.74% | 10.94% | 0.494 |
| 10%-15% | 4.06% | 4.05% | 6.79% | 0.488 |
| 15%-30% | 0.81% | 0.81% | 2.42% | 0.475 |

The quadrature and Monte Carlo Gaussian columns agree to within MC error. Relative to the
Gaussian model the t copula makes the equity tranche cheaper and the senior tranches
several times more expensive. Fitting a Gaussian copula to those t prices needs a base correlation
of about 0.5 rather than the latent 0.30, and it slopes downward with detachment (0.508 to 0.475).
This is a stylised reproduction of why a single-correlation Gaussian copula cannot match
market tranches, not a calibration to market data: the "market" here is a synthetic t-copula model.

## Caveats

Homogeneous pool, constant LGD, a single horizon and expected loss only. Tranche *spreads* need
a loss curve over time and a discounting convention; that, heterogeneous pools and random
recovery are natural extensions.
