"""
check_option.py -- price a real listed option with your optpricer engines,
and now: compute your actual odds.

HOW TO USE
  1. Edit the CONFIG block below.
  2. From your activated (.venv) terminal:   python check_option.py
     The first run prints every expiry date Yahoo has for your ticker,
     numbered -- pick the one you want, set EXPIRY_INDEX, run again.
  3. Run it during US market hours (9:30-16:00 New York). After the close,
     bid/ask quotes go stale and the comparisons stop meaning much.

WHAT IT PRINTS
  - live quote, realized vol vs implied vol
  - model values, Greeks, early-exercise premium
  - time-decay table + chart, stock-move scenarios
  - YOUR ODDS: probability the stock ever TOUCHES the strike/breakeven
    before expiry (first-passage formula), probability of finishing at each
    outcome level (worthless / in-the-money / profitable / doubled), a
    100,000-path simulation that cross-checks the formulas and adds what
    formulas can't do: your P/L distribution and the odds that a +50% /
    +100% sell moment ever appears.

Needs (inside the .venv):  pip install yfinance matplotlib
"""

import math
from datetime import datetime

import numpy as np
import yfinance as yf
from scipy.stats import norm

from optpricer import (price, vanilla, MarketData, GBM,
                       BlackScholesEngine, LatticeEngine,
                       ArbitrageViolationError)
from optpricer.analytic import implied_vol, bs_price
from optpricer.models import make_rng

# ======================= CONFIG -- edit these =======================
TICKER       = "POET"   # any stock/ETF with listed options: "MSFT", "SPY", ...
EXPIRY_INDEX = 5        # which expiry from the printed list (0 = nearest)
OPTION_TYPE  = "call"   # "call" or "put"
STRIKE       = None     # None = strike closest to the stock price, or e.g. 230.0
RATE         = 0.039     # risk-free rate: use the current ~3-month T-bill yield
DIV_YIELD    = 0.0    # the stock's dividend yield (0.0 if it pays none)

DRIFT        = None     # expected annual stock return used ONLY in the odds
                        # section. None = market-neutral (RATE - DIV_YIELD),
                        # which is the assumption baked into every option
                        # price. Put in your own view (e.g. 0.10) to see how
                        # the odds shift -- prices are left untouched, because
                        # pricing must stay market-neutral even when your
                        # forecast doesn't.
MC_PATHS     = 100_000  # simulated futures in the odds section
# ====================================================================

if OPTION_TYPE not in ("call", "put"):
    raise SystemExit('OPTION_TYPE must be "call" or "put"')

# ---------- 1. live market data ------------------------------------------
tk = yf.Ticker(TICKER)
spot = float(tk.history(period="1d")["Close"].iloc[-1])

expiries = tk.options
print(f"\n{TICKER}: spot = {spot:.2f}")
print("available expiries:")
for i, e in enumerate(expiries):
    print(f"  [{i}] {e}")

expiry = expiries[EXPIRY_INDEX]
days = max((datetime.strptime(expiry, "%Y-%m-%d") - datetime.now()).days, 1)
T = days / 365.0
print(f"\nusing [{EXPIRY_INDEX}] {expiry}   ({days} days out, T = {T:.3f} years)")

chain = tk.option_chain(expiry)
table = chain.calls if OPTION_TYPE == "call" else chain.puts

target = spot if STRIKE is None else float(STRIKE)
idx = (table["strike"] - target).abs().to_numpy().argmin()
row = table.iloc[idx]
K = float(row["strike"])

bid, ask = float(row["bid"]), float(row["ask"])
if bid > 0 and ask > 0:
    market = 0.5 * (bid + ask)
    print(f"{OPTION_TYPE} K={K:g}: bid {bid:.2f} / ask {ask:.2f}  ->  mid {market:.2f}")
else:
    market = float(row["lastPrice"])
    print(f"{OPTION_TYPE} K={K:g}: NO LIVE QUOTES (market closed or illiquid strike);")
    print(f"  falling back to last trade = {market:.2f}. Rerun during market hours.")

# ---------- 2. two views of volatility -----------------------------------
# The model can't tell you a price until YOU tell it a volatility. So we
# look at it from two directions:
#   realized vol -- how much the stock actually wiggled over the past year
#   implied  vol -- the wiggle the market's price is betting on (solved
#                   backwards from the quote by your library)
hist = tk.history(period="1y")["Close"]
realized = float(np.std(np.diff(np.log(hist.to_numpy()))) * math.sqrt(252))

try:
    iv = implied_vol(market, spot, K, T, RATE, DIV_YIELD, OPTION_TYPE)
    yiv = row.get("impliedVolatility", None)
    extra = ""
    if yiv is not None and np.isfinite(float(yiv)) and float(yiv) > 0:
        extra = f"   (Yahoo's own solver says {float(yiv):.1%})"
    print(f"\nrealized vol (past year):  {realized:.1%}")
    print(f"implied  vol (this quote): {iv:.1%}{extra}")
except ArbitrageViolationError:
    # Happens mostly for deep in-the-money AMERICAN puts: their market price
    # can legitimately sit above the European no-arbitrage bound the solver
    # enforces. Not a bug, and usually not free money either.
    iv = realized
    print("\nCould not solve an implied vol: the quote sits outside European")
    print("no-arbitrage bounds (normal for deep-ITM American puts).")
    print(f"Using realized vol {realized:.1%} for the rest of the report.")

# ---------- 3. what the models say this option is worth ------------------
mkt = MarketData(spot=spot, rate=RATE, dividend_yield=DIV_YIELD)
opt_eu = vanilla(OPTION_TYPE, K, T)                # European-style contract
opt_am = vanilla(OPTION_TYPE, K, T, "american")    # what's actually listed on US stocks

fair_hist = price(opt_eu, mkt, BlackScholesEngine(GBM(realized))).price
res_iv    = price(opt_eu, mkt, BlackScholesEngine(GBM(iv)))
am_value  = price(opt_am, mkt, LatticeEngine(GBM(iv), "lr", steps=1001)).price
intrinsic = max(spot - K, 0.0) if OPTION_TYPE == "call" else max(K - spot, 0.0)

print("\n----------------------------- verdict -----------------------------")
print(f"market mid                                   : {market:9.2f}")
print(f"model value IF future = past year's wiggle   : {fair_hist:9.2f}"
      f"   (gap {market - fair_hist:+.2f})")
print(f"American value at the market's implied vol   : {am_value:9.2f}"
      f"   (early-exercise premium {am_value - res_iv.price:+.2f})")
print(f"intrinsic value (exercise right now)         : {intrinsic:9.2f}")
print("A positive gap on the second line = the market charges MORE than")
print("history justifies. That is usually the volatility risk premium --")
print("an insurance markup, not a mispricing.")

g = res_iv.greeks
print("\nsensitivities at the implied vol (per 1 option; x100 per contract):")
print(f"  delta {g['delta']:+.3f}   -> P/L for a $1 stock move")
print(f"  theta {g['theta'] / 365:+.4f}  -> value lost per calendar day")
print(f"  vega  {g['vega'] * 0.01:+.4f}  -> P/L per 1 vol-point change")
print(f"  gamma {g['gamma']:+.4f}  -> how fast delta itself changes")

# ---------- 4. what it SHOULD cost over time ------------------------------
# Hold the stock price and volatility frozen at today's values and let only
# the calendar move: this is pure time decay, the rent an option buyer pays.
print("\n---------------- value over time (stock & vol frozen) -------------")
checkpoints = sorted({days, int(days * 0.75), int(days * 0.5), int(days * 0.25),
                      10, 5, 2, 1}, reverse=True)
checkpoints = [d for d in checkpoints if 1 <= d <= days]
decay_rows = []
for d in checkpoints:
    v = price(vanilla(OPTION_TYPE, K, d / 365.0, "american"), mkt,
              LatticeEngine(GBM(iv), "lr", steps=501)).price
    decay_rows.append((d, v))
print(f"{'days left':>10} {'model value':>12} {'decay/day':>10}")
for j, (d, v) in enumerate(decay_rows):
    if j == 0:
        print(f"{d:>10} {v:>12.2f} {'-':>10}")
    else:
        d0, v0 = decay_rows[j - 1]
        print(f"{d:>10} {v:>12.2f} {(v0 - v) / (d0 - d):>10.3f}")
print(f"{'expiry':>10} {intrinsic:>12.2f}   (whatever is intrinsic remains)")

# ---------- 5. what if the stock moves today ------------------------------
print("\n---------------- value if the stock jumped right now --------------")
print(f"{'stock move':>10} {'stock':>9} {'option':>9} {'P/L per contract':>18}")
for m in (-0.10, -0.05, 0.0, 0.05, 0.10):
    mkt2 = MarketData(spot=spot * (1 + m), rate=RATE, dividend_yield=DIV_YIELD)
    v = price(opt_am, mkt2, LatticeEngine(GBM(iv), "lr", steps=501)).price
    print(f"{m:>+9.0%} {spot * (1 + m):>9.2f} {v:>9.2f} {100 * (v - market):>+17.0f}$")
print("(P/L assumes you paid today's mid; 1 contract = 100 shares.)")

# ---------- 6. YOUR ODDS ---------------------------------------------------
# Two independent routes to the same probabilities:
#   FORMULA -- the lognormal model gives closed forms for (a) where the
#     stock finishes (the N(d2) family) and (b) whether it ever TOUCHES a
#     level on the way (the first-passage / reflection-principle formula).
#   SIMULATED -- draw MC_PATHS possible futures with your library's GBM
#     engine and simply count. Touch counting uses the Brownian-bridge
#     crossing correction so the discrete grid matches continuous
#     monitoring (the same trick as the barrier pricer). If the two columns
#     agree, you can trust both; the simulation then adds things no formula
#     covers: your P/L distribution and sell-moment odds.
#
# HONESTY NOTES, because this section is where self-deception is easiest:
#   * Default drift is market-neutral (RATE - DIV_YIELD): these are the
#     odds already priced into the option, which is why the simulated MEAN
#     P/L comes out ~zero -- the premium IS the fair charge for these odds.
#     Setting DRIFT to your own view changes the odds, not the edge: the
#     edge would have to come from your view being better than the market's.
#   * The wiggle used is the option's implied vol, constant over the whole
#     window -- no earnings jump, no vol crush, no fat tails. Real
#     distributions are lumpier than this bell curve.
#   * Sell-moment values reprice with the European formula at constant vol
#     (a close, slightly conservative proxy for American puts).
prem = market
mu = (RATE - DIV_YIELD) if DRIFT is None else float(DRIFT)
nu = mu - 0.5 * iv * iv          # drift of the log price
volT = iv * math.sqrt(T)
is_call = OPTION_TYPE == "call"

def p_finish_beyond(level: float) -> float:
    """Model probability the stock FINISHES past `level` in this option's
    favorable direction (above for calls, below for puts)."""
    if level <= 0.0:
        return 0.0 if is_call else 0.0
    d = (math.log(spot / level) + nu * T) / volT
    p_above = float(norm.cdf(d))
    return p_above if is_call else 1.0 - p_above

def p_touch(level: float) -> float:
    """Model probability the stock trades AT `level` at least once before
    expiry (continuous monitoring, first-passage formula)."""
    if (is_call and spot >= level) or (not is_call and spot <= level):
        return 1.0                                   # already there
    b = math.log(level / spot)
    if is_call:                                      # up-cross, b > 0
        p = (norm.cdf((nu * T - b) / volT)
             + math.exp(2 * nu * b / (iv * iv)) * norm.cdf((-nu * T - b) / volT))
    else:                                            # down-cross, b < 0
        p = (norm.cdf((b - nu * T) / volT)
             + math.exp(2 * nu * b / (iv * iv)) * norm.cdf((b + nu * T) / volT))
    return float(min(max(p, 0.0), 1.0))

breakeven = K + prem if is_call else K - prem

print("\n---------------------------- your odds ----------------------------")
drift_note = ("market-neutral drift (RATE - DIV_YIELD) -- the odds already in "
              "the price" if DRIFT is None else
              f"YOUR drift view of {mu:+.1%}/yr -- odds now reflect your forecast")
print(f"assumptions: vol {iv:.1%} constant, {drift_note}")
print(f"simulating {MC_PATHS:,} possible futures", end=" ... ", flush=True)

n_steps = int(min(max(2 * days, 16), 120))
times = np.linspace(0.0, T, n_steps + 1)
paths = GBM(iv).sample_paths(spot, mu, 0.0, times, MC_PATHS, make_rng(0))
S_T = paths[:, -1]
print("done")

def mc_finish_beyond(level: float) -> float:
    return float((S_T > level).mean()) if is_call else float((S_T < level).mean())

def mc_touch(level: float) -> float:
    if (is_call and spot >= level) or (not is_call and spot <= level):
        return 1.0
    hit = (paths >= level).any(axis=1) if is_call else (paths <= level).any(axis=1)
    rng = make_rng(1)
    dt = T / n_steps
    for j in range(n_steps):                # bridge correction between grid points
        a, b2 = paths[:, j], paths[:, j + 1]
        same = ~hit & (((a < level) & (b2 < level)) if is_call
                       else ((a > level) & (b2 > level)))
        if same.any():
            la = np.log(level / a[same])
            lb = np.log(level / b2[same])
            p_cross = np.exp(-2.0 * la * lb / (iv * iv * dt))
            idx = np.nonzero(same)[0][rng.random(int(same.sum())) < p_cross]
            hit[idx] = True
    return float(hit.mean())

print("\nA) chance the stock EVER TOUCHES a level before expiry")
print("   (a touch is a chance to sell -- it does not have to last)")
print(f"{'level':>28} {'formula':>9} {'simulated':>10}")
for name, lvl in (("strike", K), ("your breakeven", breakeven)):
    if lvl > 0:
        print(f"{name + f' ({lvl:.2f})':>28} {p_touch(lvl):>8.1%} {mc_touch(lvl):>9.1%}")

print("\nB) chance of each outcome AT EXPIRY")
ladder = [("beyond today's price", spot),
          ("in the money (past strike)", K),
          ("profitable (past breakeven)", breakeven)]
dbl = K + 2 * prem if is_call else K - 2 * prem
if dbl > 0:
    ladder.append(("doubles your money", dbl))
print(f"{'outcome':>28} {'formula':>9} {'simulated':>10}")
for name, lvl in ladder:
    print(f"{name:>28} {p_finish_beyond(lvl):>8.1%} {mc_finish_beyond(lvl):>9.1%}")
print(f"{'expires worthless':>28} {1 - p_finish_beyond(K):>8.1%} "
      f"{1 - mc_finish_beyond(K):>9.1%}")

payoff = np.maximum(S_T - K, 0.0) if is_call else np.maximum(K - S_T, 0.0)
pnl = 100.0 * (payoff - prem)
print("\nC) your P/L per contract at expiry (simulated)")
print(f"   mean {pnl.mean():+9.0f}$   median {np.median(pnl):+9.0f}$")
print(f"   worst 10% of futures: {np.percentile(pnl, 10):+9.0f}$ or worse")
print(f"   best  10% of futures: {np.percentile(pnl, 90):+9.0f}$ or better")
if DRIFT is None:
    print("   (mean ~ $0 is the point: under the market's own odds the premium")
    print("    is a fair charge -- the model prices these odds, it can't beat them)")

# sell-moment odds: reprice the option along every path, every day
vmax = np.zeros(MC_PATHS)
vmin = np.full(MC_PATHS, np.inf)
for j in range(n_steps + 1):
    tau = T - times[j]
    v = np.asarray(bs_price(paths[:, j], K, tau, RATE, DIV_YIELD, iv, OPTION_TYPE),
                   dtype=float)
    np.maximum(vmax, v, out=vmax)
    np.minimum(vmin, v, out=vmin)
print("\nD) chance a SELL MOMENT ever appears before expiry (simulated)")
print(f"   option worth +50% or more at some point : {(vmax >= 1.5 * prem).mean():6.1%}")
print(f"   option worth 2x or more at some point   : {(vmax >= 2.0 * prem).mean():6.1%}")
print(f"   option down -50% or more at some point  : {(vmin <= 0.5 * prem).mean():6.1%}")
print("   (these assume vol stays put; an earnings date inside the window")
print("    breaks that assumption in both directions)")

# ---------- 7. optional chart ---------------------------------------------
try:
    import matplotlib.pyplot as plt

    dd = [r[0] for r in decay_rows] + [0]
    vv = [r[1] for r in decay_rows] + [intrinsic]
    plt.figure(figsize=(7, 4.2))
    plt.plot(dd, vv, "o-", label=f"model value (vol {iv:.0%})")
    plt.axhline(intrinsic, ls="--", c="gray", label="intrinsic")
    plt.gca().invert_xaxis()                       # time flows left -> right
    plt.xlabel("days until expiry")
    plt.ylabel("option value ($)")
    plt.title(f"{TICKER} {expiry} {K:g} {OPTION_TYPE}: time decay")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("option_decay.png", dpi=130)
    print("\nchart saved to option_decay.png -- opening it now (close to exit)")
    plt.show()
except ImportError:
    print("\n(no chart: run 'pip install matplotlib' inside the .venv to get one)")