# optpricer

A Python options-pricing library with an unusual obsession: **proving its own
numbers are right.** It prices European and American options through closed
forms, lattice trees, and Monte Carlo simulation — and every price is
cross-checked by an independent method, every error bar is statistically
tested, and every technique ships with a demonstration of where it breaks.

It also includes a command-line tool that analyzes **real listed options**:
pull a live quote, back out the implied volatility, see the Greeks, watch the
time decay, and compute the probability of every outcome — including the odds
the stock ever touches your breakeven before expiry.

## Highlights

- **Pricing engines:** Black–Scholes closed form (9 Greeks), CRR /
  Leisen–Reimer / trinomial lattices, Monte Carlo with composable variance
  reduction, Owen-scrambled quasi-Monte Carlo, Heston stochastic volatility,
  Merton jump-diffusion
- **American options done properly:** Longstaff–Schwartz regression Monte
  Carlo (lower bound) plus an Andersen–Broadie dual (upper bound), so the true
  price is *bracketed* — a wide gap diagnoses a weak model instead of hiding it
- **Validation as a feature:** 210 tests in ~13 s at 94% line coverage;
  put–call parity to machine precision (~1e-12); convergence *rates* fitted
  and asserted, not eyeballed; a 100-seed statistical test that the Monte
  Carlo error bars themselves are honest
- **Real-market analysis tool** (`check_option.py`): implied vol vs realized
  vol, Greeks in plain English, time-decay chart, stock-move scenarios, and a
  probability report where closed-form odds are cross-checked against 100,000
  simulated futures

## Install

```bash
git clone <your-repo-url>
cd optpricer
python -m venv .venv
.venv\Scripts\activate          # Windows   (source .venv/bin/activate on mac/linux)
pip install -e .
pip install yfinance matplotlib  # only needed for the real-market tool
pytest                           # 210 tests, ~13 s
```

## Quick start (library)

```python
from optpricer import (price, vanilla, MarketData, GBM,
                       BlackScholesEngine, LatticeEngine, LongstaffSchwartzEngine)

opt = vanilla("call", strike=100, maturity=1.0)
mkt = MarketData(spot=100, rate=0.05, dividend_yield=0.02)

# closed form + all Greeks
r = price(opt, mkt, BlackScholesEngine(GBM(sigma=0.20)))
r.price, r.greeks["delta"], r.greeks["vanna"]

# American put: tree value, plus a Monte Carlo lower/upper bracket around it
am, mkt2 = vanilla("put", 100, 1.0, "american"), MarketData(100, 0.10, 0.0)
tree = price(am, mkt2, LatticeEngine(GBM(0.20), "lr", steps=1001))
lsm  = price(am, mkt2, LongstaffSchwartzEngine(GBM(0.20), n_paths=200_000,
                                               n_steps=50, seed=42,
                                               dual=True, n_inner=512))
lsm.price <= tree.price <= lsm.diagnostics["upper_bound"]   # True
```

Every stochastic engine returns `(price, std_error, ci)` — an estimate
without an error bar isn't an estimate. One `price(option, market, engine)`
entry point; swap the engine, keep everything else.

## Analyze a real option

Edit the CONFIG block at the top of `check_option.py` (ticker, expiry,
strike, call/put) and run it during US market hours:

```bash
python check_option.py
```

Example output (abridged):

```
META: spot = 648.00
call K=650: bid 16.24 / ask 16.54  ->  mid 16.39
realized vol (past year):  34.8%
implied  vol (this quote): 42.1%

sensitivities:  delta +0.500   theta -0.98/day   vega +0.41/vol-pt

A) chance the stock EVER TOUCHES a level before expiry
                       level   formula  simulated
                strike (650)    96.2%     96.2%
       your breakeven (666.39)  66.6%     66.7%

B) chance of each outcome AT EXPIRY
  in the money (past strike)    47.3%     47.3%
 profitable (past breakeven)    32.9%     33.0%
           expires worthless    52.7%     52.7%

C) your P/L per contract at expiry (simulated)
   mean       +10$   median     -1639$
   (mean ~ $0 is the point: under the market's own odds the premium
    is a fair charge -- the model prices these odds, it can't beat them)

D) chance a SELL MOMENT ever appears before expiry
   option worth +50% or more at some point :  54.1%
   option down -50% or more at some point  :  75.8%
```

The "formula vs simulated" columns are the library's philosophy in
miniature: the closed-form first-passage probability and a 100,000-path
simulation (with Brownian-bridge crossing correction) computed
independently, agreeing to a tenth of a percent.

## What's inside

| module | contents |
|---|---|
| `optpricer.analytic` | Black–Scholes + 9 Greeks, Black-76, implied-vol solver (Newton + Brent fallback, no-arbitrage checks), barrier / Asian closed forms with discrete-monitoring correction, Heston characteristic function, Merton series |
| `optpricer.lattice` | CRR, Leisen–Reimer, trinomial trees; American exercise; Richardson extrapolation; early-exercise boundary as output |
| `optpricer.mc` | exact GBM simulation; antithetic, control variates, importance sampling — independently toggleable and composable; scrambled-Sobol QMC with Brownian bridge; pathwise / likelihood-ratio / finite-difference Greeks |
| `optpricer.american` | Longstaff–Schwartz (ITM-only regression, Laguerre basis, two-pass low-bias) and Andersen–Broadie dual upper bound |
| `optpricer.models` | GBM (exact), Heston (Andersen QE), Merton (exact jumps) — any process composes with any payoff |
| `check_option.py` | the real-market analysis tool built on top of all of it |

## How it's validated (the interesting part)

Most pricing code checks that numbers look reasonable. This library checks
that they're *right*, using methods that share no code:

- **Independent cross-checks** — the Heston model is priced by both a Fourier
  characteristic-function method and an Andersen QE path simulator; they must
  agree within Monte Carlo noise, including under a stress case where the
  Feller condition fails.
- **Error bars are themselves tested** — 100 independent runs must produce
  95% confidence intervals that contain the known answer 88–100 times, and
  the empirical scatter must match the reported standard errors.
- **Convergence rates are fitted, not asserted loosely** — log-error vs
  log-steps regression must give CRR a slope near −1 and Leisen–Reimer near
  −2 (measured: −1.00 and −1.98).
- **Failure modes are demonstrated on purpose** — antithetic variates doing
  nothing for symmetric payoffs, pathwise Greeks silently failing on digital
  options, Richardson extrapolation backfiring off-center: each is a pinned
  test, so the documentation's warnings are executable.
- **American prices come with proof** — the LSM lower bound and
  Andersen–Broadie upper bound bracket the independently computed tree value;
  the duality gap shrinks like 1/n_inner exactly as theory predicts (measured:
  0.24 → 0.12 → 0.06 as inner paths double).

Full numbers in [BENCHMARKS.md](BENCHMARKS.md) and `coverage.txt`;
regenerate them with `python studies/benchmark.py`.

## Figures

`python studies/convergence_study.py` produces, in `studies/out/`:

- `lattice_convergence.png` — fitted convergence rates, and where Richardson
  extrapolation helps vs where it amplifies error
- `mc_convergence.png` — Monte Carlo's n^-1/2 law vs quasi-Monte Carlo
- `qmc_dimension.png` — QMC's advantage across dimensions (20–84× with the
  Brownian bridge; fading to ~3× without it)
- `exercise_boundary.png` — the American put's early-exercise boundary,
  including the K·r/q terminal limit when dividends exceed rates

## What this tool won't do — on purpose

It won't find mispricings or predict returns. The probabilities it computes
are the odds *already embedded in the market price* — which is why the
simulated mean P/L of a fairly-priced option comes out to ~zero, a fact the
tool prints rather than hides. What it delivers is measurement: what an
option is worth under stated assumptions, how sensitive it is, what odds
you're being charged for, and how fast the clock is costing you. The model
assumes smooth lognormal motion at constant volatility; real markets jump,
and implied volatility moves (especially through earnings) — limitations
documented next to every method they affect.

## References

Black & Scholes (1973) · Merton (1973, 1976) · Cox, Ross & Rubinstein (1979)
· Leisen & Reimer (1996) · Heston (1993) · Longstaff & Schwartz (2001) ·
Andersen & Broadie (2004) · Andersen (2008) · Owen (1997) · Glasserman,
*Monte Carlo Methods in Financial Engineering* (2004)
