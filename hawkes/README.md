# Hawkes processes: self-exciting event clustering

Exponential-kernel Hawkes process for clustered arrivals (trades, quote updates, jumps): exact
O(N) likelihood, Ogata thinning simulation, maximum-likelihood fit, and time-rescaling and
Fano-factor diagnostics against a Poisson benchmark.

## Model

$$\lambda(t)=\mu+\sum_{t_i<t}\alpha\,e^{-\beta (t-t_i)},\qquad n=\frac{\alpha}{\beta}$$

$n$ is the branching ratio (expected direct children per event). The process is stationary iff
$n<1$, with mean rate $\mu/(1-n)$. The log-likelihood

$$\ell=\sum_i\ln\lambda(t_i)-\mu T-\frac{\alpha}{\beta}\sum_i\bigl(1-e^{-\beta(T-t_i)}\bigr)$$

is evaluated with the recursion $A_{i+1}=e^{-\beta\Delta_i}(1+A_i)$, $\lambda(t_i)=\mu+\alpha A_i$.
By the time-rescaling theorem, $\tau_i=\int_{t_{i-1}}^{t_i}\lambda(s)\,ds$ are iid Exp(1) under the
true model; a KS test on them checks the fit. For long windows the count Fano factor tends to
$1/(1-n)^2$ (a Poisson process has 1).

## Files

| File | Purpose |
|---|---|
| `hawkes.py` | simulation, intensity, likelihood, MLE (log-parametrised, 3 starts), time-rescaling, Fano theory |
| `test_hawkes.py` | 11 tests: recursion equals brute-force likelihood/intensity, simulated mean rate, Poisson limit, parameter recovery, fit beats Poisson, KS accepts truth and rejects a flat model, Fano factor |
| `run_hawkes.py` | reproduces every table and the figure below |

Run: `pip install -r ../requirements.txt && python run_hawkes.py` (about 90 s); tests with
`pytest hawkes -q` from the repo root.

## Study (simulated data; truth $\mu=0.5,\ \alpha=0.8,\ \beta=1.6,\ n=0.5$)

### Parameter recovery, mean [std] over 40 fits

| horizon | events | mu | alpha | beta | branching n |
|---|---|---|---|---|---|
| 250 | 246 | 0.489 [0.081] | 0.803 [0.180] | 1.629 [0.484] | 0.504 [0.067] |
| 1000 | 1000 | 0.503 [0.028] | 0.815 [0.084] | 1.646 [0.183] | 0.497 [0.031] |
| 4000 | 4035 | 0.499 [0.017] | 0.804 [0.047] | 1.593 [0.092] | 0.505 [0.017] |

$\beta$ and $\alpha$ are individually noisy in short samples, while the ratio $n$ is well pinned
down; the standard errors shrink roughly as $1/\sqrt{N}$.

### Branching ratio towards criticality (mean rate fixed at 1, horizon 2000, 40 fits each)

| true n | mean n-hat | std | KS rejects at 5% |
|---|---|---|---|
| 0.3 | 0.290 | 0.029 | 0% |
| 0.5 | 0.490 | 0.026 | 0% |
| 0.7 | 0.693 | 0.022 | 0% |
| 0.9 | 0.889 | 0.021 | 0% |

A small downward bias of about 0.01 appears, and no rejections at the 5% level in this design.
That is the expected behaviour under the true model, not evidence of power; the power check is the
Poisson comparison below.

### Hawkes vs Poisson (one sample, 2087 events)

| model | loglik | BIC | KS p (time rescaling) |
|---|---|---|---|
| Poisson | -1998.1 | 4003.9 | 1.98e-58 |
| Hawkes | -1658.4 | 3339.8 | 0.927 |

Fitted: $\mu=0.522,\ \alpha=0.867,\ \beta=1.733,\ n=0.500$.

![Hawkes study](hawkes_study.png)

Left: fitted intensity (spikes at each event, exponential decay) and event ticks. Middle: counts per
window are far more dispersed than Poisson. Right: the empirical Fano factor follows the exact
theory and approaches $1/(1-n)^2=4$.

## Limitations

Synthetic data only, single exponential kernel, univariate and unmarked. Real order-flow
intensity usually needs power-law kernels, intraday seasonality and multivariate (buy/sell)
interaction; none of that is estimated here.
