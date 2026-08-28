# optpricer

A small, carefully validated option-pricing library: closed forms, lattices,
Monte Carlo with composable variance reduction, American Monte Carlo with
duality-based upper bounds, stochastic volatility and jumps -- one
`price(option, market, engine)` entry point over swappable engines.

The point of the project is not breadth but *trustworthiness*: every number
has at least one independent cross-check, error bars are themselves tested
(coverage over 100 seeds, not just point accuracy), convergence *rates* are
fitted and asserted rather than eyeballed, and every method's failure modes
are documented next to the method -- several of them demonstrated in the
test suite on purpose.

```
pip install -e .
pytest                                  # 210 tests, ~13 s on one core, 94% coverage
python studies/convergence_study.py    # the four figures in studies/out/
python studies/benchmark.py            # regenerates BENCHMARKS.md
```

## Quick start

```python
from optpricer import (price, vanilla, MarketData, GBM,
                       BlackScholesEngine, LatticeEngine,
                       MonteCarloEngine, LongstaffSchwartzEngine)

opt = vanilla("call", strike=100, maturity=1.0)
mkt = MarketData(spot=100, rate=0.05, dividend_yield=0.02)

r = price(opt, mkt, BlackScholesEngine(GBM(sigma=0.20)))
r.price, r.greeks["delta"], r.greeks["vanna"]

am   = vanilla("put", 100, 1.0, "american")
mkt2 = MarketData(100, 0.10, 0.0)

tree = price(am, mkt2, LatticeEngine(GBM(0.20), "lr", steps=1001,
                                     return_boundary=True))
tree.price                                    # 4.8159
tree.diagnostics["exercise_boundary"]         # (times, S*) arrays

lsm = price(am, mkt2, LongstaffSchwartzEngine(
    GBM(0.20), n_paths=200_000, n_steps=50, seed=42,
    dual=True, n_outer=600, n_inner=512))
lsm.price                                     # LSM lower bound
lsm.diagnostics["upper_bound"]                # Andersen-Broadie dual
lsm.diagnostics["duality_gap"]                # small = basis is adequate

qmc = price(opt, mkt, MonteCarloEngine(GBM(0.20), n_paths=2**16,
                                       qmc=True, qmc_replicates=16, seed=1))
qmc.price, qmc.std_error                      # SE from randomized replicates
```

Every stochastic engine returns `(price, std_error, ci)` -- a price without
an error bar is not an estimate, it is a rumor. Deterministic engines return
`std_error = 0` and a degenerate interval, so downstream code handles one
shape.

Options on futures (Black-76) need no separate engine: set
`MarketData(spot=F, rate=r, dividend_yield=r)` -- the carry cancels and any
engine here prices the futures option. The dedicated `black76_price` /
`black76_greeks` functions wrap exactly this, with one correction worth
knowing: **rho**. Under Black-76 the rate appears *only* in discounting, so
dV/dr = -T V, not the BSM rho; the suite pins this against a finite
difference.

## What is inside

| layer | contents |
|---|---|
| `optpricer.analytic` | BSM price + nine Greeks (delta, gamma, vega, theta, rho, vanna, volga, charm, speed), Black-76, implied vol (Newton with Brenner-Subrahmanyam seed, Brent safeguard, no-arbitrage checks that raise `ArbitrageViolationError`), geometric-Asian closed form, Reiner-Rubinstein barrier + Broadie-Glasserman-Kou discrete-monitoring shift, Heston characteristic-function pricer (little-trap form), Merton series with a rigorous tail bound |
| `optpricer.lattice` | CRR, Leisen-Reimer, Boyle trinomial; European/American; Richardson extrapolation; tree Greeks; **early-exercise boundary as a first-class output** |
| `optpricer.mc` | exact-GBM engine; antithetic, control variates (terminal stock, European, geometric-Asian), exponential-tilt importance sampling -- independently toggleable *and composable*; Owen-scrambled Sobol QMC with Brownian-bridge ordering and randomized-replicate error bars; pathwise / likelihood-ratio / CRN finite-difference Greeks |
| `optpricer.american` | Longstaff-Schwartz (ITM-only regression, weighted-Laguerre basis, two-pass low-bias) and the Andersen-Broadie dual upper bound (nested sub-simulation, pilot-beta European control variate, ITM-restricted max) |
| `optpricer.models` | GBM (exact), Heston (Andersen QE with martingale correction), Merton (exact jump simulation). Models are orthogonal to payoffs, so any process composes with any path-readable payoff |
| `optpricer.engines` | the `PricingEngine` implementations used above |

## The mathematics, briefly, and where the code honors it

**Black-Scholes-Merton.** Delta-hedging the option with the stock removes
the dW term and forces the riskless-growth PDE; equivalently, under the
risk-neutral measure the discounted price is a martingale and

    V = e^{-rT} E[payoff(S_T)],   S_T = S e^{(r-q-sigma^2/2)T + sigma sqrt(T) Z}.

Evaluating the lognormal integral gives the closed form in d1, d2. The
implementation cares about the *ends* of that formula: deep tails are
computed in log space via `log_ndtr` as `e^{a1}(1 - e^{a2-a1})`, because the
naive difference of two tiny terms is pure cancellation -- the suite asserts
a K = 1e5 strike prices positive, finite, monotone, below 1e-100. The T -> 0
and sigma -> 0 limits map d1, d2 to +-inf explicitly (the sign of the
*forward* moneyness decides the step), which reproduces intrinsic /
discounted-forward-intrinsic exactly, NaN-free.

**Greeks.** First-order Greeks are the textbook expressions; the
second-order family (vanna, volga, charm, speed) all reduce cleanly using
the identity

    S e^{-qT} phi(d1) = K e^{-rT} phi(d2),

which is why they share the vega kernel. Validation runs two independent
ways: high-order central differences of the price, and **complex-step
differentiation** -- for analytic f, Im f(x + ih)/h is exact with no
subtractive cancellation even at h = 1e-20 (scipy's erf accepts complex
arguments, so the test rebuilds BSM over the complex plane). Agreement is at
machine precision, which finite differences alone can never certify.

**Implied volatility.** Newton from the Brenner-Subrahmanyam seed
`sigma_0 = sqrt(2 pi / T) p / S` converges in a handful of iterations near
the money; deep out of the money the sigma -> price map flattens to a shelf
(vega ~ 1e-5 at five sigma), Newton stalls, and a bisection-safeguarded
Brent on a widening bracket takes over. Quotes outside the static
no-arbitrage bounds raise `ArbitrageViolationError` loudly, with the bounds
in the message; a solver that silently returns *some* vol for a bad quote is
a footgun. A quote exactly at intrinsic returns sigma = 0 by design.

**Lattices.** CRR converges O(1/N) with an oscillation from how nodes
straddle the strike; Leisen-Reimer *centers the tree on the strike* via the
Peizer-Pratt inversion, killing the oscillation and giving clean O(1/N^2).
The suite does not assert "close": it regresses log|err| on log N and
asserts the fitted slope (CRR in (-1.35, -0.7); LR below -1.7). Richardson
extrapolation 2V(2N) - V(N) cancels the leading a/N term *only when the
error really is smooth in 1/N*: spectacular at the money, and it *amplifies*
the parity wiggle off-center -- both regimes are asserted in tests and drawn
in `studies/out/lattice_convergence.png`.

The American put's early-exercise boundary is returned as data, not left as
a by-product: the backward pass records the deepest exercised node per date,
refines the crossing by linear interpolation in continuation-minus-intrinsic,
and appends the theoretical terminal limit S*(T-) = K min(1, r/q) for the
put (K max(1, r/q) for the call) -- the q > r case, where the boundary ends
at K r/q rather than K, is a pinned test and a plotted curve.

**Monte Carlo.** GBM is simulated *exactly* in log space, so the martingale
test E[S_t e^{-(r-q)t}] = S_0 is a bug detector, not a bias measurement.
Every price ships with an SE and CI, and the suite's **coverage test** runs
100 independent nominal-95% intervals and requires 88-100 of them to contain
the known answer, with empirical-std / mean-reported-SE inside [0.8, 1.25]
-- validating the error bars themselves, which is the part most MC code
never tests.

Variance reduction is composable, and each technique ships with its
counter-example. Antithetic pairs cancel the odd-in-Z part of a payoff:
they cut a call's SE but do essentially nothing for the symmetric
|S_T - F| (demonstrated in tests and in BENCHMARKS.md). Control-variate
betas are estimated on an *independent pilot slice* and applied to the rest,
because a beta estimated on the same paths correlates with their noise and
biases the estimator -- the same discipline reappears inside the American
dual. Importance sampling exponentially tilts the drift toward the strike
and rescues a 10-sigma OTM price that plain MC at 200k paths estimates as
exactly zero.

**Quasi-Monte Carlo.** Owen-scrambled Sobol points through the inverse
normal CDF, with the **Brownian bridge** spending the well-distributed early
coordinates on the coarse structure of the path (terminal point first, then
midpoints). Error bars come from R independent scramblings -- QMC points are
not IID, so the pseudo-MC SE formula is *wrong* for them; randomization is
the honest fix. `studies/out/qmc_dimension.png` shows the equal-budget gain:
with the bridge, 20-84x across d = 2..256; with natural ordering the edge
fades to ~3x by d = 256. QMC is restricted to GBM and refuses to compose
with antithetic/IS (guards raise): scrambling already randomizes, and
reweighting or mirroring points destroys the low-discrepancy structure.

**American Monte Carlo.** LSM regresses discounted realized continuation
values on basis functions of the state, **in-the-money paths only** (the
exercise decision only exists there; OTM paths pollute the fit where it
matters), with a weighted-Laguerre basis in S/K whose design matrices stay
five to six orders of magnitude better conditioned than raw monomials
(numbers in BENCHMARKS.md; SVD least squares survives the monomials, a
normal-equations solver would not). Two facts make the estimator's bias
direction *provable*:

* the fitted policy is *some* stopping rule, and the expected payoff of any
  stopping rule is at most the supremum over stopping rules -- the price;
* pricing runs on paths *independent* of the fit (two-pass), so the
  in-sample foresight bias -- the regression peeking at the future of the
  very paths being priced -- is gone.

Hence `diagnostics["bias"] = "low ..."` in the result itself, as data.

**Duality (Andersen-Broadie 2004).** For *any* martingale M with M_0 = 0,

    V_0 <= E[ max_k ( h~_k - M_k ) ]      (h~ = discounted payoff),

with equality at the Doob martingale of the true value process; the gap is
second-order in the policy's suboptimality. The implementation builds M
from the *lower-bound process* L_k = value of following the LSM policy from
date k, estimated by nested sub-simulation: e_j = mean of n_inner one-step
launches that then follow the policy (an unbiased estimate of E_j[L_{j+1}]),
with e_j reused as the continuation-state value at date j so consecutive
increments telescope and each batch is launched exactly once per (path,
date). Three refinements matter in practice, all documented in the code:

* a **European control variate with per-date beta from a reserved pilot
  slice** of outer paths. beta = 1 is *wrong* here: early exercise truncates
  the payoff distribution, so Var(L) < Var(E) and unit beta over-corrects --
  a mistake this implementation made once and keeps as a docstring warning;
* the max is **restricted to in-the-money dates** (plus maturity). Valid,
  because optimal stopping never exercises OTM; and strictly tightening,
  because it deletes pure-noise exceedance terms from the max;
* sub-simulation noise enters *inside* the max, so by Jensen it can only
  raise the estimate: the bound stays valid at any n_inner, just
  conservative, with bias O(1/n_inner).

That last point is measurable. The benchmark sweep (n_inner = 128/256/512)
fits gap = a + b/n_inner and finds a ~ 0.003, b ~ 30: the observed gap at
modest budgets is almost entirely nested-simulation bias, and the order-3
policy itself sits within ~0.003 of optimal. **A gap that does not shrink
like 1/n_inner is the diagnostic for a weak regression basis.** The bracket
LSM - 3 SE <= tree <= upper + 3 SE is asserted in the tests and reported in
BENCHMARKS.md. A cheaper `method="value"` dual (one-step readout of an
all-paths value regression) is provided for comparison; its wider gap
reflects global polynomial fit quality and *demonstrates* the diagnostic.

**MC Greeks.** Pathwise differentiates the payoff (lowest variance, needs
Lipschitz payoffs; the derivative-inside-expectation swap is dominated
convergence), likelihood-ratio differentiates the *density* (payoff can be
arbitrary, price paid in variance), CRN finite differences bump with the
same seed so the noise cancels in the difference. The digital option is the
standard trap and is kept as a demonstration: pathwise returns an honest 0
with the true delta more than 10 LR-standard-errors away, while LR and
CRN-FD both recover it.

**Heston.** Andersen's QE scheme switches between a moment-matched
quadratic-Gaussian branch and an exponential-plus-atom branch on
psi = s^2/m^2. The atom at zero is the point: when Feller fails the variance
process really does pile mass at zero, and a sampler must represent it --
Euler-type schemes cannot, which is why the library warns (once, at
construction) but proceeds happily. A martingale correction keeps E[S_t]
exact. Validation is *architectural*: the same model priced through the
little-trap characteristic function -- Fourier code sharing nothing with
the sampler -- agrees within MC noise in the standard regime *and* under a
Feller-violating stress (kappa = 1, xi = 1, rho = -0.9). The CF itself must
pass psi(-i) = forward to 1e-12, satisfy put-call parity to 1e-10, and
collapse to Black-Scholes as xi -> 0.

**Merton.** Jumps are simulated exactly (Poisson count per step, lumped
normal jump sizes), and the closed form is the Poisson-weighted BS series
with a *rigorous* truncation bound on the discarded tail, reported in
`diagnostics["tail_bound"]` (~1e-11 at the default 12 terms for the
benchmark parameters). lambda = 0 reduces to Black-Scholes to 1e-12, in one
term.

## Design decisions worth defending

**Frozen dataclasses that validate at construction.** `MarketData(spot=-5)`
raises immediately with the reason, not three stack frames deep inside a
pricer; `PriceResult` refuses to carry NaN or inf at all. Engines are frozen
too -- configuration is data, reusable and comparable.

**Randomness.** `PCG64` generators only, seeded through
`SeedSequence.spawn()` for parallel streams -- spawned children are
statistically independent *by construction*, unlike `seed+i` offsets of the
legacy `RandomState`, which can correlate. Same (seed, chunking) is
bit-reproducible, including under `n_jobs > 1`, and the tests assert bit
equality, not approximate equality.

**Process is orthogonal to payoff.** Models produce paths; payoffs read
paths. Heston-under-Asian or Merton-under-barrier costs zero new code, and
the composition guards live in one place (the engine), where they can raise
with pointers instead of silently doing the wrong thing.

**Pilot discipline everywhere.** Any coefficient estimated from data
(control-variate beta, the dual's per-date beta) is estimated on data that
is then *discarded from the estimator*. It costs a few percent of budget and
buys exact unbiasedness -- cheap insurance, uniformly applied.

**Errors are loud and specific.** A CRR step count that pushes the
risk-neutral probability outside (0, 1) names dt and sigma and tells you
what to change; an analytic engine handed an Asian payoff names the engine
that can price it; an ITM-vs-value coefficient mismatch in the dual explains
which regression it expected.

## When each method breaks (read this before trusting any of them)

*Closed forms* break the moment the contract or dynamics move off their
assumptions -- the barrier formula prices *continuous* monitoring only (the
BGK shift H e^{+-0.5826 sigma sqrt(T/m)} maps it to equidistant discrete
monitoring, and only equidistant), and the K < H < S barrier case is
deliberately `NotImplementedError` with a pointer to MC rather than a wrong
formula.

*Trees* scale exponentially with dimension and cannot see path-dependence
without state augmentation; Leisen-Reimer is vanilla-centric (it centers on
a single strike); Richardson extrapolation needs a smooth error expansion
and *backfires* on oscillatory CRR errors (right panel of the lattice
figure).

*Plain MC* converges at n^{-1/2} regardless of dimension -- which is both
its glory and its indictment: four times the paths for half the error,
forever. Error bars are only as good as their coverage; that is why coverage
itself is tested.

*Antithetic* needs a payoff with an odd-in-Z component (fails on symmetric
payoffs, shown). *Control variates* need genuine correlation and an honest
beta (pilot, or bias). *Importance sampling* with a badly chosen tilt
silently *increases* variance through heavy-tailed likelihood ratios; the
auto-drift here targets the strike, which is right for OTM vanillas and not
a universal answer. A known caveat, documented rather than hidden: composing
IS with the terminal-stock control variate on very deep OTM strikes is
unbiased but the weighted control w(S - E S) is heavy-tailed, so the
*reported SE itself* becomes unreliable -- prefer plain IS there.

*QMC* pays off when effective dimension is low: smooth integrands, bridge
ordering. It fades on high effective dimension and discontinuous integrands
(digitals, barriers), needs randomization for any error bar at all, and is
GBM-only here.

*LSM* is only as good as its basis -- basis risk is invisible from the lower
bound alone, which is precisely what the dual is for. Under Heston the
Markov state is (S, v) and a basis in S alone is *wrong*; the library
refuses (with the reason) rather than quietly misprice.

*The dual* is conservative by Jensen at finite n_inner (bias ~ 1/n_inner,
measured); its cost is O(n_outer x n_inner x n_steps^2) path-steps; the
cheap `value` variant inherits every weakness of a global low-order
polynomial fit of the value surface.

*Pathwise Greeks* need Lipschitz payoffs (digitals: silent zero,
demonstrated); *LR Greeks* multiply variance; *plain FD without CRN* has
O(1/h^2) variance and is not offered.

*QE* has per-step bias at coarse dt (tests use 32-65 steps/year); the
*Heston CF* integrand oscillates and the quadrature is tuned for sane
parameter ranges, cross-checked against QE precisely because quadrature
failures are quiet. *Merton's series* needs more terms as lambda T grows
(the tail bound says how many; it is checked, not assumed).

*Parallelism*: chunked joblib exists and is bit-reproducible, but this
sandbox has one vCPU, so BENCHMARKS.md reports one-core times and makes no
speedup claims it cannot demonstrate.

## Reproducing everything

```
pytest --cov=optpricer --cov-report=term-missing   # coverage.txt is this output
python studies/convergence_study.py                # ~5 s   -> studies/out/*.png
python studies/benchmark.py                        # ~35 s  -> BENCHMARKS.md
```

Layout: `src/optpricer/` (library), `tests/` (210 tests), `studies/`
(figures + benchmark scripts), `BENCHMARKS.md`, `coverage.txt`.

## Selected references

Black & Scholes (1973); Merton (1973, 1976); Cox, Ross & Rubinstein (1979);
Boyle (1986); Leisen & Reimer (1996); Brenner & Subrahmanyam (1988); Reiner
& Rubinstein (1991); Broadie, Glasserman & Kou (1997); Longstaff & Schwartz
(2001); Andersen & Broadie (2004); Andersen (2008, QE); Heston (1993);
Albrecher et al. (2007, little trap); Owen (1997, scrambled nets);
Glasserman, *Monte Carlo Methods in Financial Engineering* (2004).
