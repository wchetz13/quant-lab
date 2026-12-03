# Binomial and trinomial trees

A recombining tree prices an option by backward induction over a discretised risk-neutral
process:

$$
V_i^{n} = e^{-r\,\Delta t}\,\mathbb{E}^{\mathbb{Q}}\!\left[V^{n+1}\mid \text{node } i\right],
\qquad V_i^{n} \leftarrow \max\!\big(V_i^{n},\,h(S_i^{n})\big)\ \text{(American)}
$$

Trees are the workhorse for American exercise and for Greeks without simulation noise, but the
price converges slowly and *non-monotonically*: the payoff kink sits somewhere between two
terminal nodes, and where it sits changes with $n$. This project implements the standard
remedies and measures them against Black–Scholes.

## Methods (`trees.py`)

| Method | Idea |
|---|---|
| `crr` | Cox–Ross–Rubinstein: $u=e^{\sigma\sqrt{\Delta t}},\ d=1/u$, so $ud=1$ |
| `jr` | Jarrow–Rudd: equal-probability-style tree with the drift built into $u,d$ |
| `lr` | Leisen–Reimer: probabilities from the Peizer–Pratt inversion of $N(d_1),N(d_2)$, which centres the tree on the strike (odd $n$) |
| `trinomial_price` | Boyle trinomial in log space, spacing $\Delta x=\sigma\sqrt{3\Delta t}$, moments matched |
| `bbs_price` | Broadie–Detemple: the final step is replaced by the Black–Scholes formula, removing the kink |
| `bbsr_price` | BBS with Richardson extrapolation, $2V(n)-V(n/2)$ |

All binomial parameterisations match the risk-neutral mean $e^{(r-q)\Delta t}$ exactly (tested).
`binomial_greeks` reads delta, gamma and theta from the first two layers of a CRR tree; because
$ud=1$ the middle node at step 2 sits at spot, so theta needs no bump.

## Results

Reproduce with `python run_trees.py` (all numbers below come from that script).

![Convergence](convergence.png)

**European put**, $S=100,\ K=105,\ T=1,\ r=5\%,\ q=2\%,\ \sigma=25\%$. Black–Scholes $=10.800398$.
Absolute error:

| Method | n=10 | n=25 | n=50 | n=100 | n=200 | n=400 |
|---|---:|---:|---:|---:|---:|---:|
| CRR | 1.6e-01 | 9.3e-02 | 3.3e-02 | 2.1e-02 | 1.0e-02 | 4.1e-03 |
| Jarrow-Rudd | 1.7e-01 | 1.0e-01 | 3.0e-02 | 2.5e-02 | 1.1e-02 | 6.3e-03 |
| Leisen-Reimer | 3.6e-03 | 7.5e-04 | 1.8e-04 | 4.8e-05 | 1.2e-05 | 3.1e-06 |
| Trinomial | 9.0e-02 | 4.7e-02 | 1.3e-03 | 8.3e-03 | 5.5e-03 | 8.2e-04 |
| BBS | 6.4e-02 | 2.8e-02 | 1.4e-02 | 7.1e-03 | 3.4e-03 | 1.8e-03 |
| BBSR | 1.3e-02 | 6.6e-04 | 5.9e-04 | 5.6e-04 | 2.2e-04 | 1.3e-04 |

- CRR, JR and the trinomial all converge at $O(1/n)$ but not smoothly (the trinomial's 1.3e-3
  at $n=50$ is a lucky strike alignment, not better convergence).
- Leisen–Reimer is smooth and over 1000 times more accurate than CRR at $n=400$ here.
- BBS is smooth and halves the error each time $n$ doubles; Richardson then removes the leading
  term, but the remaining error is not monotone.

**American put**, $S=K=100,\ r=5\%,\ q=0,\ \sigma=20\%,\ T=1$. Reference is BBSR at $n=4000$
($6.09038$), so it is a converged tree value, not an independent closed form.

| Method | n=50 | n=200 | n=800 | time n=800 (ms) |
|---|---:|---:|---:|---:|
| CRR | 6.07373 | 6.08638 | 6.08940 | 16 |
| Jarrow-Rudd | 6.11806 | 6.08731 | 6.09028 | 17 |
| Leisen-Reimer | 6.08357 | 6.08881 | 6.09001 | 14 |
| Trinomial | 6.05391 | 6.08141 | 6.08813 | 15 |
| BBS | 6.09899 | 6.09295 | 6.09111 | 98 |
| BBSR | 6.09364 | 6.09075 | 6.09046 | 119 |

BBS costs more because the last layer is evaluated with a Python-level Black–Scholes call per
node; it could be vectorised. Timings are single runs on one machine and only indicative.

**Early-exercise premium and tree Greeks** (CRR, $n=1000$, $K=100$):

| Spot | European | American | Premium | Delta | Gamma | Theta |
|---:|---:|---:|---:|---:|---:|---:|
| 80 | 16.9826 | 20.0000 | 3.0174 | -1.0000 | -0.0000 | 0.0000 |
| 90 | 10.2151 | 11.4934 | 1.2783 | -0.6833 | 0.0313 | -1.4178 |
| 100 | 5.5715 | 6.0896 | 0.5181 | -0.4111 | 0.0230 | -2.2402 |
| 110 | 2.7873 | 2.9879 | 0.2005 | -0.2236 | 0.0147 | -2.1747 |
| 120 | 1.2928 | 1.3678 | 0.0751 | -0.1111 | 0.0082 | -1.6351 |

At spot 80 the put is exercised immediately (price equals intrinsic $K-S=20$, delta $-1$, zero
gamma and theta). The delta and gamma at that boundary are read from nodes that are all in the
exercise region, so they are exact there but jump discontinuously nearby; near the exercise
boundary tree gamma is unreliable.

## Barrier options (`barrier.py`)

`barrier_price` is the Reiner–Rubinstein closed form for continuously monitored barriers (all eight
call/put, up/down, in/out combinations, zero rebate; $\text{in}+\text{out}=\text{vanilla}$ is tested for
several strikes). `barrier_tree_price` prices the knock-out on a lattice and gets the knock-in as
vanilla minus knock-out.

A tree only checks the barrier at nodes, so it prices a *discretely* monitored option and misses
excursions between steps: the naive tree **over-prices knock-outs** and converges only like
$O(1/\sqrt{n})$. Three schemes are compared:

| Scheme | Idea |
|---|---|
| `naive` | CRR tree, kill nodes at or beyond $H$ |
| `bgk` | Broadie–Glasserman–Kou: move the barrier toward the spot by $e^{\pm\beta\sigma\sqrt{\Delta t}}$, $\beta\approx0.5826$ |
| `ritchken` | Trinomial with stretch $\lambda\ge1$ chosen so $H$ sits exactly on a node layer: $\lambda\sigma\sqrt{\Delta t}\cdot N=\ln(S/H)$ |

Reproduce with `python trees/run_barrier.py`. $S=K=100,\ T=1,\ r=5\%,\ q=2\%,\ \sigma=25\%$; signed
error is tree minus closed form.

**Down-and-out call, $H=90$** (closed form 8.138811):

| n | naive | bgk | ritchken |
|---:|---:|---:|---:|
| 25 | +1.57516 | -0.19726 | +0.01714 |
| 100 | +0.76182 | -0.24358 | +0.00418 |
| 400 | +0.29877 | -0.24227 | +0.00104 |
| 800 | +0.03045 | +0.03045 | +0.00047 |
| 1600 | +0.03856 | +0.03856 | +0.00026 |

**Up-and-out call, $H=125$** (closed form 1.308133):

| n | naive | bgk | ritchken |
|---:|---:|---:|---:|
| 25 | +0.39431 | -0.30598 | -0.10410 |
| 100 | +0.02044 | +0.02044 | -0.02623 |
| 400 | +0.01676 | +0.01676 | -0.00615 |
| 800 | +0.11718 | -0.04158 | -0.00295 |
| 1600 | +0.03011 | +0.03011 | -0.00149 |

![Barrier convergence](barrier_convergence.png)

- Ritchken's error is smooth and roughly halves each time $n$ doubles ($O(1/n)$), and by $n=1600$ it is
  one to two orders of magnitude below the others (it is not better at every small $n$, e.g.
  the up-and-out call at $n=100$).
- The naive error is erratic: it depends on how far the barrier sits from the nearest node layer
  and jumps as $n$ changes (the barrier-position problem), not just on $n$.
- BGK is only a *continuous-monitoring* correction: on a binomial lattice the shifted barrier
  often lands in the same node layer as the original (BGK equals naive in the rows where the two
  columns match), and when it does cross a layer it can overshoot. It works for Monte Carlo with
  discrete monitoring; on a tree the barrier must be aligned with the nodes, which is what
  Ritchken's stretch does.

## Tests (`test_trees.py`, `test_barrier.py`)

24 tests in `test_trees.py`: convergence to Black–Scholes for every method and both option types, matching the
risk-neutral mean, put–call parity on the European tree, American $\ge$ European and $\ge$
intrinsic, American call without dividends equals European, deep ITM put equals intrinsic,
binomial and trinomial agreeing on an American put, the ~6.09 American put benchmark, Greeks vs
finite differences of Black–Scholes, monotonicity in volatility, and input validation.

`test_barrier.py` (25 tests) checks in+out=vanilla for all eight types and three strikes, the far-barrier limit, the closed form against a Brownian-bridge Monte Carlo, Ritchken convergence and error decay, the naive tree over-pricing knock-outs, in/out parity on every lattice, and input validation.

```bash
pip install -r requirements.txt
pytest -q trees
python trees/run_trees.py
python trees/run_barrier.py
```
