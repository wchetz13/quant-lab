# Risk attribution: Euler decomposition of volatility, VaR and ES

Portfolio risk is not additive across assets, but it can be *allocated*. Volatility, VaR and
Expected Shortfall are all positively homogeneous of degree one in the weights $w$, so Euler's
theorem splits each one exactly:

$$
R(w) = \sum_i w_i \frac{\partial R}{\partial w_i}, \qquad
\text{CR}_i = w_i \frac{\partial R}{\partial w_i}.
$$

| Measure | Component of asset $i$ |
|---|---|
| Volatility | $w_i (\Sigma w)_i / \sigma_p$ |
| Gaussian VaR / ES | $-w_i\mu_i + k\, w_i (\Sigma w)_i/\sigma_p$, with $k = z_{1-\alpha}$ or $\varphi(z_{1-\alpha})/\alpha$ |
| Scenario ES | $\mathbb{E}[-w_i r_i \mid L \ge \text{VaR}]$ |
| Scenario VaR | $\mathbb{E}[-w_i r_i \mid L = \text{VaR}]$ (kernel-smoothed) |

`risk.py` implements each of these, plus Cornish–Fisher VaR, the diversification ratio, and a
multivariate Student-t simulator with a prescribed covariance.

- Scenario ES components sum to the empirical ES exactly, because the tail average is linear in the $r_i$.
- Scenario VaR components need a conditioning window, since one scenario alone is noise. A boxcar window of $\pm 0.25\alpha$ in rank is used, and the reported total is the window-average loss so the split stays additive.

## Study

`run_study.py` takes four assets (weights 40/20/30/10%) with Student-t($\nu=4$) returns whose mean and
covariance match a Gaussian model. Output is saved in `study_output.txt`.

![Attribution](attribution.png)

**Levels differ, shares do not.** The Gaussian 99% ES is 2.09% of portfolio value. The t(4) truth, from
4M scenarios, is 2.91%, so the Gaussian model understates tail risk by about 28%. The *allocation* of that
risk is almost unchanged:

| Asset | Weight | Vol share | Gaussian ES share | True ES share |
|---|---|---|---|---|
| Equity | 40% | 41.1% | 41.1% | 41.0% |
| HY credit | 20% | 30.2% | 30.2% | 30.3% |
| Treasuries | 30% | 13.1% | 13.1% | 13.1% |
| Commodity | 10% | 15.6% | 15.6% | 15.7% |

This is a property of elliptical distributions: VaR and ES are then proportional to $\sigma_p$ (plus the mean
term), so the Euler shares equal the volatility shares. It holds for the t, but *not* for skewed or
tail-dependent joint laws, where the scenario method is needed and volatility shares will mislead. The study
does not test such laws.

**Sampling error.** The standard deviation of the estimated 1% ES share (200 samples per size) falls from
about 0.04–0.06 at 1,000 scenarios to 0.005–0.006 at 100,000. It scales roughly as $n^{-1/2}$, and at
1,000 scenarios an asset's share is uncertain by about ±10 points (2 s.d.). Historical component ES on
short samples should not be read to the first decimal.

## Run

```bash
pip install -r ../requirements.txt
python run_study.py     # prints the tables above and writes attribution.png
pytest -q
```

The tests check additivity, finite-difference agreement with $w_i\,\partial R/\partial w_i$, agreement of
scenario ES with the Gaussian closed form on Gaussian data, the t simulator's moments, and that the Gaussian
model understates t tails.
