"""Convergence and behavior studies. Produces four figures in studies/out/:

1. lattice_convergence.png -- |error| vs N, log-log, with FITTED slopes:
   CRR ~ N^-1, Leisen-Reimer ~ N^-2, trinomial ~ N^-1, and CRR+Richardson in
   the two regimes that decide whether extrapolation is a good idea (strike
   on the lattice center line: spectacular; off-center: the CRR parity
   oscillation violates the smooth a/N expansion and Richardson AMPLIFIES
   the wiggle).
2. mc_convergence.png -- RMSE over 30 independent seeds vs n_paths for plain
   MC (fitted ~ n^-1/2) against randomized-QMC standard error (~ n^-0.8ish
   for this smooth 1-D integrand).
3. qmc_dimension.png -- QMC accuracy gain over pseudo-MC at equal budget as
   the nominal dimension grows (arithmetic Asian, d monitoring dates), with
   and without the Brownian bridge: the bridge keeps the EFFECTIVE dimension
   low, which is the honest story of where QMC keeps paying and where raw
   QMC fades.
4. exercise_boundary.png -- the American put early-exercise boundary as a
   first-class output, with the theoretical terminal limits K min(1, r/q).

Run:  python studies/convergence_study.py       (~1 min, single core)
"""
from __future__ import annotations

import math
import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from optpricer.analytic import bs_price
from optpricer.lattice import binomial_price, richardson, trinomial_price
from optpricer.mc.engine import MonteCarloEngine
from optpricer.models import GBM
from optpricer.payoffs import AsianPayoff, VanillaPayoff
from optpricer.types import MarketData, OptionType, vanilla

OUT = pathlib.Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

S, R, Q, T, SIG = 100.0, 0.05, 0.02, 1.0, 0.25
G = GBM(SIG)
MKT = MarketData(S, R, Q)


def fitted_slope(N, err):
    return np.polyfit(np.log(N), np.log(np.abs(err)), 1)[0]


# --------------------------------------------------------------------- fig 1
def lattice_figure():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, K in zip(axes, (100.0, 105.0)):
        ref = bs_price(S, K, T, R, Q, SIG, "call")
        po = VanillaPayoff(OptionType.CALL, K)
        N_even = np.array([16, 32, 64, 128, 256, 512, 1024, 2048])
        N_odd = N_even + 1

        def err_of(fn, Ns):
            return np.array([abs(fn(int(n)) - ref) for n in Ns])

        crr = err_of(lambda n: binomial_price(S, R, Q, T, SIG, po, n, "crr")["price"], N_even)
        lr = err_of(lambda n: binomial_price(S, R, Q, T, SIG, po, n, "lr")["price"], N_odd)
        tri = err_of(lambda n: trinomial_price(S, R, Q, T, SIG, po, n)["price"], N_even)
        rich = err_of(lambda n: richardson(
            lambda m: binomial_price(S, R, Q, T, SIG, po, m, "crr")["price"], n),
            N_even[:-1])

        ax.loglog(N_even, crr, "o-", label=f"CRR (slope {fitted_slope(N_even, crr):.2f})")
        ax.loglog(N_odd, lr, "s-", label=f"Leisen-Reimer (slope {fitted_slope(N_odd, lr):.2f})")
        ax.loglog(N_even, tri, "^-", label=f"trinomial (slope {fitted_slope(N_even, tri):.2f})")
        ax.loglog(N_even[:-1], np.maximum(rich, 1e-12), "d--",
                  label="CRR + Richardson")
        ax.set_xlabel("steps N")
        ax.set_title(f"K = {K:.0f} ({'strike on center line' if K == S else 'off-center'})")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("|price error| vs Black-Scholes")
    fig.suptitle("Lattice convergence: fitted rates, and where Richardson helps")
    fig.tight_layout()
    fig.savefig(OUT / "lattice_convergence.png", dpi=150)
    plt.close(fig)
    print("fig 1: lattice_convergence.png")


# --------------------------------------------------------------------- fig 2
def mc_figure():
    call = vanilla("call", 100.0, T)
    ref = bs_price(S, 100.0, T, R, Q, SIG, "call")
    Ns = np.array([1_000, 4_000, 16_000, 64_000])
    R_SEEDS = 30
    rmse = []
    for n in Ns:
        errs = [MonteCarloEngine(G, n_paths=int(n), seed=s).price(call, MKT).price - ref
                for s in range(R_SEEDS)]
        rmse.append(float(np.sqrt(np.mean(np.square(errs)))))
    rmse = np.array(rmse)

    qmc_se = []
    for n in Ns:
        n2 = 2 ** int(round(math.log2(n)))  # Sobol wants powers of two
        r = MonteCarloEngine(G, n_paths=n2, qmc=True, qmc_replicates=16,
                             seed=1).price(call, MKT)
        qmc_se.append(r.std_error * math.sqrt(16))  # per-replicate accuracy at n2 pts

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.loglog(Ns, rmse, "o-",
              label=f"plain MC RMSE, 30 seeds (slope {fitted_slope(Ns, rmse):.2f})")
    ax.loglog(Ns, qmc_se, "s-",
              label=f"randomized QMC (slope {fitted_slope(Ns, np.array(qmc_se)):.2f})")
    ax.set_xlabel("paths n")
    ax.set_ylabel("error")
    ax.set_title("MC error ~ n^-1/2; scrambled-Sobol QMC beats it (1-D payoff)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "mc_convergence.png", dpi=150)
    plt.close(fig)
    print("fig 2: mc_convergence.png")


# --------------------------------------------------------------------- fig 3
def qmc_dimension_figure():
    dims = [2, 16, 64, 256]
    n = 2**11
    reps = 12
    gain_bb, gain_raw = [], []
    for d in dims:
        opt = vanilla("call", 100.0, T)
        object.__setattr__(opt, "payoff",
                           AsianPayoff(OptionType.CALL, 100.0, "arithmetic"))
        se_ps = MonteCarloEngine(G, n_paths=n * reps, n_steps=d,
                                 seed=2).price(opt, MKT).std_error
        # compare at equal TOTAL budget: reps replicates of n points
        se_bb = MonteCarloEngine(G, n_paths=n, n_steps=d, qmc=True,
                                 qmc_replicates=reps, brownian_bridge=True,
                                 seed=3).price(opt, MKT).std_error
        se_nb = MonteCarloEngine(G, n_paths=n, n_steps=d, qmc=True,
                                 qmc_replicates=reps, brownian_bridge=False,
                                 seed=3).price(opt, MKT).std_error
        gain_bb.append(se_ps / se_bb)
        gain_raw.append(se_ps / se_nb)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.semilogx(dims, gain_bb, "o-", label="QMC + Brownian bridge")
    ax.semilogx(dims, gain_raw, "s--", label="QMC, natural ordering")
    ax.axhline(1.0, color="k", lw=0.8, alpha=0.6)
    ax.text(dims[-1], 1.05, "parity with pseudo-MC", ha="right", fontsize=8)
    ax.set_xlabel("nominal dimension d (Asian monitoring dates)")
    ax.set_ylabel("SE(pseudo) / SE(QMC) at equal budget")
    ax.set_title("QMC gain vs dimension: the bridge keeps effective dimension low")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "qmc_dimension.png", dpi=150)
    plt.close(fig)
    print("fig 3: qmc_dimension.png  gains bb:",
          [f"{g:.1f}" for g in gain_bb], " raw:", [f"{g:.1f}" for g in gain_raw])


# --------------------------------------------------------------------- fig 4
def boundary_figure():
    put = VanillaPayoff(OptionType.PUT, 100.0)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for (r, q), style in (((0.10, 0.00), "-"), ((0.10, 0.15), "--")):
        out = binomial_price(100, r, q, 1.0, 0.20, put, 800, "crr",
                             american=True, return_boundary=True)
        tb, sb = out["boundary"]
        lim = 100.0 * min(1.0, r / q) if q > 0 else 100.0
        ax.plot(tb, sb, style, label=f"r={r:.0%}, q={q:.0%}  (S*(T-) = {lim:.1f})")
        ax.plot([1.0], [lim], "k*", ms=10)
    ax.axhline(100.0, color="gray", lw=0.8, alpha=0.6)
    ax.set_xlabel("time t (years)")
    ax.set_ylabel("early-exercise boundary S*(t)")
    ax.set_title("American put boundary (CRR 800): exercise below the curve;\n"
                 "stars mark the theoretical terminal limit K min(1, r/q)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "exercise_boundary.png", dpi=150)
    plt.close(fig)
    print("fig 4: exercise_boundary.png")


if __name__ == "__main__":
    t0 = time.time()
    lattice_figure()
    mc_figure()
    qmc_dimension_figure()
    boundary_figure()
    print(f"total {time.time() - t0:.1f}s -> {OUT}")
