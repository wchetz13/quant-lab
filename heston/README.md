# Heston stochastic volatility

Black–Scholes holds volatility constant, so it can't produce the volatility smile seen in every
equity options market. Heston (1993) makes variance a mean-reverting square-root process that is
correlated with the stock:

$$
dS_t = (r - q) S_t\,dt + \sqrt{v_t}\,S_t\,dW^S_t, \qquad
dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW^v_t, \qquad
d\langle W^S, W^v\rangle_t = \rho\,dt
$$

This folder prices European options three independent ways (Fourier inversion, the COS method and Monte Carlo) and checks that they agree.

## Fourier pricing

The characteristic function of $\ln S_T$ is known in closed form. Prices follow from Gil-Pelaez inversion:

$$
C = S e^{-qT} P_1 - K e^{-rT} P_2, \qquad
P_j = \frac12 + \frac1\pi \int_0^\infty \operatorname{Re}\!\left[\frac{e^{-iu\ln K}\,\varphi_j(u)}{iu}\right] du
$$

`characteristic_function` uses the "little Heston trap" form of Albrecher et al. (2007). Heston's
original form puts a complex logarithm across its branch cut once maturities get long, and the
prices it returns jump. A test prices maturities from 1 to 30 years and checks that the curve
stays smooth.

## Monte Carlo: Andersen's QE scheme

`simulate_qe` implements Andersen's (2008) quadratic-exponential scheme. Each step matches the
exact conditional mean and variance of $v_{t+\Delta}$:

- **Low dispersion** ($\psi \le 1.5$): the scheme draws a scaled non-central chi-square, $a(b+Z)^2$.
- **High dispersion**: it draws from a point mass at zero mixed with an exponential tail.

The variance can't go negative, so the scheme needs no truncation fix. That matters when the
Feller condition $2\kappa\theta \ge \xi^2$ fails, which is the usual case for calibrated equity
parameters. Euler schemes are badly biased in that regime.

## Results

The parameters are $v_0 = 0.04$, $\kappa = 1.5$, $\theta = 0.06$, $\xi = 0.6$, $\rho = -0.7$ (Feller
violated), with $S = 100$, $T = 1$, $r = 3\%$, $q = 1\%$. The QE run used 400,000 paths, 100 steps and seed 1:

| Strike | Fourier | QE Monte Carlo (± 1 s.e.) | Black–Scholes implied vol |
|---|---|---|---|
| 70 | 32.1074 | 32.0953 ± 0.0278 | 28.7% |
| 85 | 19.3569 | 19.3473 ± 0.0234 | 24.2% |
| 100 | 8.8192 | 8.8206 ± 0.0168 | 20.0% |
| 115 | 2.3863 | 2.3890 ± 0.0092 | 16.6% |
| 130 | 0.4009 | 0.4002 ± 0.0041 | 15.2% |

Both methods agree to within one standard error at every strike. Negative spot–vol correlation
produces the familiar equity skew: implied vol falls from 28.7% to 15.2% across strikes.

## Fast pricing: the COS method

`cos.py` implements Fang and Oosterlee's (2008) COS method. It truncates the density of
$y = \ln(S_T/K)$ to an interval $[a, b]$ and expands it in a cosine series. The series
coefficients come from the characteristic function, and the put payoff's coefficients are closed
form, so a price is one sum:

$$
P(K) \approx K e^{-rT} \sum_{k=0}^{N-1}
\operatorname{Re}\!\left[\varphi\!\left(\tfrac{k\pi}{b-a}\right) e^{ik\pi\frac{x-a}{b-a}}\right] U_k,
\qquad x = \ln(S/K)
$$

with the $k = 0$ term halved.

- **Puts first, calls by parity.** A call's payoff coefficients grow like $e^b$ and amplify
  truncation error. The put payoff is bounded.
- **Truncation interval.** $[a, b] = c_1 \pm L\sqrt{c_2}$ around the strikes, where $c_1, c_2$ are
  the first two cumulants of the log return. They come from finite differences of
  $\log\varphi$ at zero, so no model-specific cumulant formulas are needed.
- **One interval for every strike.** The characteristic function is evaluated only $N$ times per
  maturity, however many strikes are priced.

Output of `python run_cos.py`. Each cell is the maximum absolute call price error against
Gil-Pelaez over strikes 60–150 ($S = 100$).

**Base parameters** (the ones above, Feller violated):

| T | L | N=64 | N=128 | N=256 | N=512 | N=2048 |
|---|---|---|---|---|---|---|
| 0.1 | 12 | 3.9e-04 | 1.5e-06 | 6.7e-09 | 6.7e-09 | 6.7e-09 |
| 0.1 | 16 | 1.8e-03 | 7.6e-06 | 1.1e-09 | 7.8e-10 | 7.8e-10 |
| 0.1 | 32 | 1.8e-02 | 3.3e-04 | 2.0e-06 | 7.7e-10 | 7.8e-10 |
| 1 | 12 | 2.4e-03 | 1.6e-05 | 9.1e-06 | 9.1e-06 | 9.1e-06 |
| 1 | 16 | 7.7e-03 | 8.1e-05 | 6.5e-08 | 7.3e-08 | 7.3e-08 |
| 1 | 32 | 8.3e-02 | 4.7e-03 | 2.9e-05 | 6.3e-09 | 1.6e-09 |
| 10 | 12 | 1.0e-04 | 1.9e-09 | 9.2e-10 | 9.2e-10 | 9.2e-10 |
| 10 | 16 | 1.6e-03 | 1.1e-07 | 2.6e-13 | 2.6e-13 | 2.6e-13 |
| 10 | 32 | 1.8e-01 | 1.4e-03 | 1.3e-07 | 4.3e-14 | 2.8e-14 |

**Stress parameters** ($v_0 = \theta = 0.04$, $\kappa = 0.5$, $\xi = 1$, $\rho = -0.9$):

| T | L | N=64 | N=128 | N=256 | N=512 | N=2048 |
|---|---|---|---|---|---|---|
| 0.1 | 12 | 1.4e-02 | 6.8e-04 | 6.5e-06 | 8.0e-06 | 8.0e-06 |
| 0.1 | 16 | 3.2e-02 | 2.8e-03 | 3.9e-05 | 1.2e-07 | 7.2e-08 |
| 0.1 | 32 | 4.7e-02 | 1.5e-02 | 9.1e-04 | 1.1e-05 | 1.3e-08 |
| 1 | 12 | 1.3e-01 | 9.6e-03 | 3.3e-03 | 2.9e-03 | 2.9e-03 |
| 1 | 16 | 2.2e-01 | 3.9e-02 | 1.3e-03 | 1.7e-04 | 1.9e-04 |
| 1 | 32 | 5.9e-01 | 1.7e-01 | 3.2e-02 | 2.1e-03 | 6.5e-08 |
| 10 | 12 | 9.6e-01 | 1.7e-01 | 9.8e-03 | 3.3e-03 | 3.5e-03 |
| 10 | 16 | 1.7e+00 | 3.7e-01 | 4.2e-02 | 1.0e-03 | 4.1e-04 |
| 10 | 32 | 4.9e+00 | 1.6e+00 | 3.5e-01 | 4.1e-02 | 3.3e-06 |

Two error sources show up:

- **Series error** falls geometrically in $N$ until it hits a floor.
- **Truncation error** sets that floor, and only a wider interval lowers it. A wider interval
  needs more terms to resolve the same density, so $L$ and $N$ trade off.

On the base parameters the defaults ($N = 512$, $L = 16$) are accurate to about $10^{-7}$. The
stress case is much harder. Strong negative correlation and a badly violated Feller condition
give the log return a long left tail, so getting the error below $10^{-5}$ at every maturity needs $L = 32$ and $N = 2048$. The
cumulant rule assumes a roughly Gaussian tail and underestimates this one.

**Speed.** Pricing 100 strikes at $T = 1$ takes 110.0 ms with adaptive Gil-Pelaez quadrature and 0.50 ms with COS, about 218× faster (max difference 7.3e-08). Calibration calls the pricer thousands of times, so this is where the speed-up pays off.

## Calibration to an implied volatility surface

`calibration.py` fits $(v_0, \kappa, \theta, \xi, \rho)$ to a grid of implied vols with
`scipy.optimize.least_squares` (bounded, trust-region), using the Fourier pricer above.

**Objective.** Residuals are vega-weighted price errors,

$$
r_i = \frac{C_{\text{Heston}}(K_i, T_i) - C_{\text{mkt}}(K_i, T_i)}{\mathcal{V}^{BS}_i},
$$

where $\mathcal{V}^{BS}_i$ is the Black–Scholes vega at the quote's own vol. To first order that is
the implied-vol error, so the optimiser minimises a vol-point error without inverting
Black–Scholes at every step. Reported fit errors are always true implied-vol differences.

**Multi-start.** The surface is not convex in the parameters, so `calibrate` runs from one typical
equity start plus random starts inside a plausible region (fixed seed) and keeps the lowest cost.

**Identifiability.** At the optimum, $(J^\top J)^{-1}$ approximates the covariance of the estimates.
Its correlation matrix, and $\operatorname{cond}(J)$, show which parameters the surface can separate.
`kappa_profile` pins $\kappa$ on a grid and refits the other four, giving a profile of fit quality.

### Results

The test surface has 4 maturities (0.25–2y) × 7 strikes (80–120% of forward), generated from
$v_0=0.04$, $\kappa=1.5$, $\theta=0.06$, $\xi=0.6$, $\rho=-0.7$, $S=100$, $r=3\%$, $q=1\%$. The noisy
surface adds $N(0, 0.2\%)$ noise to each vol (0.2 vol points). Output of `python run_calibration.py`:

| | v0 | kappa | theta | xi | rho | RMSE (vol pts) |
|---|---|---|---|---|---|---|
| true | 0.0400 | 1.5000 | 0.0600 | 0.6000 | -0.7000 | |
| clean fit | 0.0400 | 1.5000 | 0.0600 | 0.6000 | -0.7000 | 0.0000 |
| noisy fit | 0.0400 | 1.4040 | 0.0607 | 0.6009 | -0.7055 | 0.1439 |

Noisy fit: max abs vol error 0.291 vol pts, cond(J) = 635. Profile over pinned kappa (noisy surface):

| kappa | theta | kappa*theta | xi | RMSE (vol pts) |
|---|---|---|---|---|
| 0.5 | 0.0951 | 0.0476 | 0.512 | 0.3129 |
| 1.0 | 0.0683 | 0.0683 | 0.561 | 0.1815 |
| 1.5 | 0.0595 | 0.0893 | 0.610 | 0.1458 |
| 2.5 | 0.0526 | 0.1315 | 0.710 | 0.2663 |
| 4.0 | 0.0488 | 0.1953 | 0.863 | 0.4447 |
| 6.0 | 0.0468 | 0.2811 | 1.074 | 0.5970 |

![Calibration](calibration_profile.png)

Reading the results:

- **Noiseless:** all five parameters are recovered to the printed precision.
- **Noisy:** the fit residual is about the noise level (it cannot do better), and $\kappa$ is the least accurate
  parameter. $v_0$, $\xi$ and $\rho$ are tight.
- **$\kappa$–$\theta$ trade-off:** their estimates have correlation −0.93 (and 0.74 with $\xi$) in the Gauss–Newton covariance.
  Pinning $\kappa$ low forces $\theta$ up and vice versa, and the profile RMSE rises on both sides of
  the truth, so on this dense surface $\kappa$ is identified but only loosely.
  With fewer maturities or a narrower strike range the profile would flatten. The data here are synthetic.

## Tests

`test_heston.py` checks:

- **Martingale property:** $\varphi(0) = 1$ and $\varphi(-i)$ equals the forward.
- **Black–Scholes limit:** with $\xi \to 0$, the model matches Black–Scholes at constant variance. When $v_0 \ne \theta$, it matches Black–Scholes at the integrated variance.
- **No static arbitrage:** call prices are decreasing and convex in strike and stay inside the model-free bounds.
- **Skew direction, put–call parity and long-maturity smoothness.**
- **Calibration (`test_calibration.py`):** noiseless parameter recovery, bounds, pinned parameters, noise-level residuals, the $\kappa$–$\theta$ anticorrelation, and a $\kappa$ profile that bottoms out at the truth.
- **COS (`test_cos.py`):** agreement with Gil-Pelaez to $10^{-6}$ at short, medium and long maturities; geometric convergence in $N$; a wider interval removing the truncation floor; the cumulant mean against its closed form; the Black–Scholes limit; put–call parity.
- **Fourier vs. QE:** the two prices agree within 4 standard errors when the Feller condition fails, and simulated paths stay finite and positive under extreme vol-of-vol.

## References

- Heston, S. (1993). A closed-form solution for options with stochastic volatility. *Review of Financial Studies* 6(2).
- Albrecher, H., Mayer, P., Schoutens, W., Tistaert, J. (2007). The little Heston trap. *Wilmott Magazine*.
- Fang, F., Oosterlee, C. W. (2008). A novel pricing method for European options based on Fourier-cosine series expansions. *SIAM Journal on Scientific Computing* 31(2).
- Andersen, L. (2008). Simple and efficient simulation of the Heston stochastic volatility model. *Journal of Computational Finance* 11(3).
