# Jump-diffusion models: Merton and Kou

Black–Scholes cannot produce the steep short-dated skew seen in equity index options: a diffusion
has almost no skew at short maturities. Adding jumps fixes that. This project implements the two
classic jump-diffusions and prices European options three independent ways so each pricer checks the others.

## Model

Under the risk-neutral measure

$$\ln\frac{S_T}{S_0} = \Big(r-q-\tfrac12\sigma^2-\lambda\kappa\Big)T + \sigma W_T + \sum_{i=1}^{N_T} Y_i,\qquad N_T\sim\text{Poisson}(\lambda T),\quad \kappa=\mathbb E[e^{Y}-1]$$

The compensator $\lambda\kappa$ keeps the discounted price a martingale (tested through
$\varphi(-i)=e^{(r-q)T}$). The jump law $Y$ defines the model:

| Model | Jump size $Y$ | Parameters |
|---|---|---|
| Merton (1976) | $\mathcal N(\mu_J,\delta_J^2)$ | $\sigma,\lambda,\mu_J,\delta_J$ |
| Kou (2002) | $+\text{Exp}(\eta_1)$ w.p. $p$, $-\text{Exp}(\eta_2)$ w.p. $1-p$ | $\sigma,\lambda,p,\eta_1>1,\eta_2$ |

Both have the characteristic function $\varphi(u)=\exp\{T[\,iu\,b-\tfrac12\sigma^2u^2+\lambda(\varphi_Y(u)-1)]\}$.

## What's here

`jump_diffusion.py`:

- **`merton_series`:** Merton's Poisson mixture of Black–Scholes prices. Given $n$ jumps the log price is normal with variance $\sigma^2T+n\delta_J^2$.
- **`cos_price`:** COS Fourier pricer for any model with a characteristic function. The truncation range uses the exact cumulants $c_1,c_2,c_4$ (`cumulants`). With a variance-only range, a left-tail truncation error of about $4\times10^{-5}$ appeared at $T=0.1$ for Merton (found by comparison with the series), and the fourth cumulant removes it.
- **`monte_carlo`:** exact simulation of $S_T$ (no time stepping) with antithetic diffusion draws.
- **`implied_smile`:** Black–Scholes implied vols of COS prices, using OTM options.

`test_jump_diffusion.py` (22 tests): martingale condition, $\lambda=0$ gives Black–Scholes, series = COS to $10^{-7}$,
put–call parity, Monte Carlo within 4 standard errors, jump sampler moments, cumulants vs finite differences
of the log characteristic function, skew sign and flattening, parameter validation.

```bash
pip install -r ../requirements.txt
pytest -q jump-diffusion        # from the repo root
cd jump-diffusion && python run_study.py
```

## Results

Parameters: $S_0=100$, $r=3\%$, $q=1\%$. Merton: $\sigma=0.15,\lambda=0.8,\mu_J=-0.10,\delta_J=0.15$. Kou: $\sigma=0.15,\lambda=1,p=0.35,\eta_1=12,\eta_2=6$.

**COS convergence** (vs the Merton series, $T=1$, strikes 80/100/120, max abs error):

| N | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| error | 3.1e-1 | 3.2e-3 | 2.1e-7 | 2.9e-13 |

Exponential convergence, reaching machine precision by $N=128$.

**Monte Carlo vs COS** ($T=1$, 400k antithetic paths): all six prices (Merton and Kou, $K=80,100,120$) lie within one standard error of COS (|z| ≤ 0.86). For example Merton $K=100$: COS 9.1827, MC 9.1734 (s.e. 0.0166).

**Implied vol (%) and the 90–110 skew (vol points):**

| T | Merton 90 / 100 / 110 | skew | Kou 90 / 100 / 110 | skew |
|---|---|---|---|---|
| 0.10 | 26.67 / 18.34 / 18.47 | 8.20 | 27.94 / 18.86 / 19.80 | 8.14 |
| 0.25 | 23.44 / 19.51 / 18.43 | 5.01 | 24.89 / 20.30 / 19.42 | 5.47 |
| 0.50 | 22.43 / 20.33 / 19.26 | 3.18 | 24.13 / 21.44 / 20.30 | 3.83 |
| 1.00 | 21.97 / 20.92 / 20.17 | 1.80 | 23.96 / 22.44 / 21.49 | 2.47 |
| 2.00 | 21.75 / 21.25 / 20.83 | 0.93 | 23.98 / 23.17 / 22.56 | 1.42 |

![Smiles](smiles.png)

- A negative mean jump gives a steep left skew at short maturities that **flattens quickly** with $T$ (here the 90–110 skew falls about 9× from $T=0.1$ to $T=2$), because the sum of many jumps tends to a Gaussian. This is the opposite of stochastic volatility, whose skew persists at long maturities, and is why jump models are usually used for short expiries.
- Kou's asymmetric exponential tails keep a more persistent skew than Merton's at these parameters; its smile is a bit more convex at the wings.

## Limitations and next steps

- Parameters are illustrative, not calibrated. Next step: calibrate Merton/Kou to a surface and compare with Heston, then add Bates (Heston plus jumps).
- Kou has no closed-form series here; COS and Monte Carlo validate each other instead.

## References

Merton (1976), "Option pricing when underlying stock returns are discontinuous"; Kou (2002), "A jump-diffusion model for option pricing", *Management Science*; Fang & Oosterlee (2008), "A novel pricing method for European options based on Fourier-cosine series expansions".
