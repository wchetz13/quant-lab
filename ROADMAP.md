# Roadmap

Running backlog for quant-lab. Issue numbers refer to this repository. Pending PRs are noted so work is not duplicated.

## Done (on main)

- [x] **heston**: Fourier pricing, QE Monte Carlo, skew
- [x] **american-options**: Longstaff–Schwartz, Bermudan tree (#1)
- [x] **svi**: smile calibration, static arbitrage checks (#4)
- [x] **sabr**: Hagan expansion, Monte Carlo, calibration (#5, PR #8)
- [x] **dupire**: local vol from an SVI surface (#7, PR #9)
- [x] **heston calibration** to an implied vol surface (#3, PR #10): multi-start bounded least squares, kappa/theta identifiability
- [x] **var-backtest**: VaR/ES forecasters with Kupiec, Christoffersen and Basel backtests (PR #11)
- [x] **yield-curve**: bootstrapping deposits and par swaps, Nelson–Siegel–Svensson (PR #12)
- [x] **purged-cv**: purged k-fold with embargo and a leakage study (#14)
- [x] **portfolio-opt**: mean-variance frontier, risk parity, Black–Litterman, estimation-error study (PR #13)
- [x] **trees**: CRR/Jarrow–Rudd/Leisen–Reimer binomial, Boyle trinomial, BBS/BBSR, tree Greeks, convergence study
- [x] **garch**: GARCH/GJR-GARCH MLE (normal/t), term-structure forecasts, QLIKE/MSE/Diebold–Mariano out-of-sample study (PR #17)
- [x] **credit-copula**: one-factor Gaussian/t copula pool losses, LHP limit, tranche expected loss, base correlation skew (first pass)

## Next

1. Heston calibration to a real (downloaded) option chain, once network access allows; compare with the synthetic study
2. yield-curve: monotone-convex interpolation, multi-curve (OIS discounting + projection), swaption/bond pricing on the curve, real Treasury data
3. portfolio-opt follow-ups: walk-forward backtest on real ETF returns, turnover/transaction-cost constraints, resampled efficiency, hierarchical risk parity
4. trees follow-ups: vectorise the BBS last layer, barrier options on trees, discrete dividends, early-exercise boundary plot
5. garch follow-ups: multi-horizon evaluation, realised-vol proxy, EGARCH, real index data, analytic gradients
6. Pairs trading with cointegration; Kelly sizing; Fama–French regressions
7. Showcase finished projects on willhetzinger.github.io (the profile README is live; keep its featured table current)
8. credit-copula follow-ups: tranche spreads from a loss curve over time with discounting, heterogeneous pools (recursion), random recovery, compound vs base correlation, link to `cds-hazard-curve` marginals once merged
