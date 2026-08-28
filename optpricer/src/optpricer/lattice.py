"""Lattice methods for European and American options (Part 2).

Three trees, one backward induction:

* **CRR** (Cox-Ross-Rubinstein): u = e^{sigma sqrt(dt)}, d = 1/u,
  p = (e^{(r-q)dt} - d)/(u - d). Converges O(1/N) with the notorious
  odd/even sawtooth: the strike's position relative to the terminal node
  grid oscillates with N.
* **Leisen-Reimer**: the tree is CENTERED ON THE STRIKE via the
  Peizer-Pratt method-2 inverse of the binomial CDF, killing the sawtooth
  and upgrading convergence to a smooth O(1/N^2) for vanillas.
* **Boyle trinomial**: an independent third discretization used as a
  cross-check; also O(1/N) but with a different error constant and a
  middle node that stays at S0 (which makes theta extraction clean).

Richardson extrapolation: for a method with a smooth leading error c/N,
    V_true ~ V(N) + c/N  and  V_true ~ V(2N) + c/(2N)
    =>  V_rich = 2 V(2N) - V(N)  cancels the O(1/N) term.
Applied to CRR European this is dramatic; for American options the value
function has a kink at the exercise boundary, the error expansion is less
clean, and Richardson helps but less reliably -- we demonstrate both
honestly in the convergence study.

Early-exercise boundary: extracted as a first-class object. At each step we
locate the node interval where (continuation - intrinsic) changes sign and
LINEARLY INTERPOLATE the crossing -- using the continuation values computed
BEFORE the Snell max (after the max, V == intrinsic identically in the
exercise region and the crossing is invisible). The known limits at expiry
are appended analytically: for a put S*(T-) = K min(1, r/q), for a call
(q > 0) S*(T-) = K max(1, r/q); with q = 0 the put boundary terminates at K
(and the American call is never exercised early at all).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.special import ndtr  # noqa: F401  (kept for symmetry with analytic)

from .types import InputValidationError, OptionType

__all__ = [
    "binomial_price",
    "trinomial_price",
    "richardson",
    "peizer_pratt",
]


# --------------------------------------------------------------------------- #
# Parameter builders
# --------------------------------------------------------------------------- #
def _crr_params(S0, K, T, r, q, sigma, steps):
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise InputValidationError(
            f"CRR risk-neutral probability p = {p:.6g} is outside (0, 1): the "
            f"discrete step admits arbitrage. This happens when the drift "
            f"outruns the tree spacing, i.e. |r - q| * sqrt(dt) >= sigma "
            f"(here dt = {dt:.6g}, sigma = {sigma}). Increase the number of "
            f"steps so that dt < (sigma / (r - q))^2, or check the inputs."
        )
    return dt, u, d, p


def peizer_pratt(z: float, n: int) -> float:
    """Peizer-Pratt method-2 inversion h^{-1}(z; n) used by Leisen-Reimer.

    Maps a Gaussian quantile z to a binomial probability such that the
    binomial CDF at the (centered) strike node matches N(z) to O(n^{-2}).
    """
    denom = n + 1.0 / 3.0 + 0.1 / (n + 1.0)
    inner = 0.25 - 0.25 * math.exp(-((z / denom) ** 2) * (n + 1.0 / 6.0))
    return 0.5 + math.copysign(math.sqrt(max(inner, 0.0)), z)


def _lr_params(S0, K, T, r, q, sigma, steps):
    """Leisen-Reimer parameters. ``steps`` MUST be odd -- with an odd number
    of steps the strike falls exactly between two terminal nodes, which is
    the whole centering trick; an even N puts a node ON the strike and the
    O(1/N^2) behaviour degrades back toward CRR's sawtooth. We coerce even
    N to N+1 and report the coercion in diagnostics rather than erroring:
    the caller asked for 'about N steps of LR', and N+1 is strictly better.
    """
    coerced = False
    if steps % 2 == 0:
        steps += 1
        coerced = True
    dt = T / steps
    vol_t = sigma * math.sqrt(T)
    if vol_t <= 0:
        raise InputValidationError("Leisen-Reimer needs sigma > 0 and T > 0")
    d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_t
    d2 = d1 - vol_t
    p = peizer_pratt(d2, steps)
    p_star = peizer_pratt(d1, steps)
    growth = math.exp((r - q) * dt)
    if not (0.0 < p < 1.0):
        raise InputValidationError(
            f"Leisen-Reimer p = {p:.6g} degenerate: the option is so far from "
            f"the money at this step count that the Peizer-Pratt inversion "
            f"saturates. Increase steps."
        )
    u = growth * p_star / p
    d = (growth - p * u) / (1.0 - p)
    if d <= 0 or u <= d:
        raise InputValidationError(
            f"Leisen-Reimer produced a degenerate tree (u={u:.6g}, d={d:.6g}); "
            "increase steps."
        )
    return steps, dt, u, d, p, coerced


# --------------------------------------------------------------------------- #
# Shared binomial backward induction
# --------------------------------------------------------------------------- #
def _backward_binomial(
    S0: float, r: float, q: float, dt: float, u: float, d: float, p: float,
    steps: int, intrinsic: Callable[[np.ndarray], np.ndarray],
    american: bool, want_boundary: bool, exercise_side: str,
):
    """Backward induction on a recombining binomial tree.

    Node prices are formed in LOG space -- ln S(i, j) = ln S0 + j ln u +
    (i - j) ln d -- which is exact and immune to the drift of repeated
    multiplication for thousands of steps.

    Returns (V0, levels, boundary_pts) where levels[i] = (S_nodes, V_nodes)
    for i in {0, 1, 2} (for Greeks) and boundary_pts is a list of
    (t_i, S*_i) crossings interpolated from continuation - intrinsic.
    """
    ln_s0, ln_u, ln_d = math.log(S0), math.log(u), math.log(d)
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    S_nodes = np.exp(ln_s0 + j * ln_u + (steps - j) * ln_d)
    V = intrinsic(S_nodes).astype(float)
    levels: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if steps <= 2:
        levels[steps] = (S_nodes, V.copy())
    boundary: list[tuple[float, float]] = []

    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        jj = np.arange(i + 1)
        Si = np.exp(ln_s0 + jj * ln_u + (i - jj) * ln_d)
        if american:
            cont = V  # continuation values, BEFORE the exercise comparison
            h = intrinsic(Si)
            if want_boundary and i >= 1:
                pt = _boundary_crossing(Si, cont, h, exercise_side)
                if pt is not None:
                    boundary.append((i * dt, pt))
            # V = max(intrinsic, continuation).
            # This single max IS the American option. Backward induction
            # computes the SNELL ENVELOPE of the discounted payoff -- the
            # smallest supermartingale dominating it -- and this line is
            # Bellman's optimality principle: at every node the holder takes
            # the better of exercising now (h) or holding one more step
            # (E_Q[e^{-r dt} V' | S] = cont). Every other line in this file
            # is identical to the European case; the entire mathematical
            # content of "American" lives here.
            V = np.maximum(h, cont)
        if i <= 2:
            levels[i] = (Si, V.copy())
    return float(V[0]), levels, boundary


def _boundary_crossing(S, cont, h, side):
    """Interpolated root of f(S) = cont(S) - h(S) at one time slice.

    In the exercise region f < 0 (intrinsic beats continuation); in the hold
    region f > 0. ``side`` = 'low' for puts (exercise at low S) or 'high'
    for calls with dividends (exercise at high S). Returns None when the
    slice contains no sign change (boundary outside the node range).
    """
    exercised = (h > cont) & (h > 0)
    if not exercised.any() or exercised.all():
        return None
    f = cont - h
    if side == "low":
        j_star = int(np.max(np.nonzero(exercised)[0]))
        if j_star + 1 > len(S) - 1:
            return None
        s0, s1 = S[j_star], S[j_star + 1]
        f0, f1 = f[j_star], f[j_star + 1]
    else:
        j_star = int(np.min(np.nonzero(exercised)[0]))
        if j_star - 1 < 0:
            return None
        s0, s1 = S[j_star - 1], S[j_star]
        f0, f1 = f[j_star - 1], f[j_star]
    if f1 == f0:
        return float(s0)
    w = f0 / (f0 - f1)
    return float(s0 + w * (s1 - s0))


def _terminal_boundary(K: float, r: float, q: float, option_type: OptionType):
    """Known limit of the exercise boundary as t -> T-.

    Put: S*(T-) = K min(1, r/q)  (q -> 0 gives K).
    Call: early exercise only exists with q > 0; S*(T-) = K max(1, r/q).
    """
    if option_type is OptionType.PUT:
        return K if q <= 0 else K * min(1.0, r / q)
    if q <= 0:
        return None  # American call on a non-dividend payer: never exercised
    return K * max(1.0, r / q)


def _tree_greeks(levels, dt, method):
    """Delta/gamma (all trees) and theta (trees whose step-2 middle node
    returns to S0: CRR and trinomial) read off the first tree levels.

    delta ~ (V_u - V_d) / (S_u - S_d) at step 1;
    gamma from the three step-2 nodes via a divided second difference;
    theta = (V(2 dt, S0) - V(0, S0)) / (2 dt) for CRR -- valid because CRR's
    middle node at step 2 is exactly S0*u*d = S0. Leisen-Reimer recenters on
    the strike, so no node returns to S0 and we do not report a tree theta
    for it (an honest None beats a wrong number).
    """
    out: dict[str, float] = {}
    if 1 not in levels or 0 not in levels:
        return out
    S1, V1 = levels[1]
    out["delta"] = float((V1[1] - V1[0]) / (S1[1] - S1[0]))
    if 2 in levels:
        S2, V2 = levels[2]
        h1 = S2[2] - S2[1]
        h2 = S2[1] - S2[0]
        gamma = ((V2[2] - V2[1]) / h1 - (V2[1] - V2[0]) / h2) / (0.5 * (S2[2] - S2[0]))
        out["gamma"] = float(gamma)
        if method == "crr":
            V0 = levels[0][1][0]
            out["theta"] = float((V2[1] - V0) / (2.0 * dt))
    return out


# --------------------------------------------------------------------------- #
# Public binomial pricer (CRR / LR)
# --------------------------------------------------------------------------- #
def binomial_price(
    S0: float, r: float, q: float, T: float, sigma: float,
    payoff, steps: int, method: str = "crr", american: bool = False,
    return_boundary: bool = False,
) -> dict:
    """Price a vanilla-style (intrinsic-bearing) payoff on a binomial tree.

    Returns dict(price, greeks, boundary, diagnostics). ``boundary`` is a
    (times, S_star) pair of ascending-time arrays (American + requested only).
    """
    if not hasattr(payoff, "intrinsic"):
        raise InputValidationError(
            "lattice engines need a payoff with .intrinsic(S) (vanilla-style); "
            f"got {type(payoff).__name__}"
        )
    if steps < 3:
        raise InputValidationError("need at least 3 steps")
    method = method.lower()
    diagnostics: dict = {"method": method, "steps": steps}
    if method == "crr":
        dt, u, d, p = _crr_params(S0, payoff.strike, T, r, q, sigma, steps)
    elif method in ("lr", "leisen-reimer"):
        steps, dt, u, d, p, coerced = _lr_params(S0, payoff.strike, T, r, q,
                                                 sigma, steps)
        diagnostics.update(steps=steps, lr_coerced_to_odd=coerced)
        method = "lr"
    else:
        raise InputValidationError(f"unknown binomial method {method!r}")

    side = "low" if payoff.option_type is OptionType.PUT else "high"
    want_b = return_boundary and american
    V0, levels, boundary = _backward_binomial(
        S0, r, q, dt, u, d, p, steps, payoff.intrinsic, american, want_b, side
    )
    greeks = _tree_greeks(levels, dt, method)
    out = {"price": V0, "greeks": greeks, "diagnostics": diagnostics,
           "boundary": None}
    if want_b:
        boundary.sort(key=lambda x: x[0])
        tb = _terminal_boundary(payoff.strike, r, q, payoff.option_type)
        ts = [b[0] for b in boundary]
        ss = [b[1] for b in boundary]
        if tb is not None:
            ts.append(T)
            ss.append(tb)
        out["boundary"] = (np.asarray(ts), np.asarray(ss))
    return out


# --------------------------------------------------------------------------- #
# Boyle trinomial
# --------------------------------------------------------------------------- #
def trinomial_price(
    S0: float, r: float, q: float, T: float, sigma: float,
    payoff, steps: int, american: bool = False,
    return_boundary: bool = False,
) -> dict:
    """Boyle (1986) trinomial tree: u = e^{sigma sqrt(2 dt)}, m = 1, d = 1/u,

        pu = [(e^{(r-q)dt/2} - e^{-sigma sqrt(dt/2)}) /
              (e^{sigma sqrt(dt/2)} - e^{-sigma sqrt(dt/2)})]^2
        pd = [(e^{sigma sqrt(dt/2)} - e^{(r-q)dt/2}) / (same denom)]^2
        pm = 1 - pu - pd.

    Independent of both binomials in construction -- the third cross-check
    the spec asks for. Middle node stays at S0, so theta reads off cleanly.
    """
    if not hasattr(payoff, "intrinsic"):
        raise InputValidationError("trinomial needs an intrinsic-bearing payoff")
    if steps < 2:
        raise InputValidationError("need at least 2 steps")
    dt = T / steps
    a = math.exp((r - q) * dt / 2.0)
    b_up = math.exp(sigma * math.sqrt(dt / 2.0))
    b_dn = 1.0 / b_up
    pu = ((a - b_dn) / (b_up - b_dn)) ** 2
    pd = ((b_up - a) / (b_up - b_dn)) ** 2
    pm = 1.0 - pu - pd
    if not (0 < pu < 1 and 0 < pd < 1 and 0 < pm < 1):
        raise InputValidationError(
            f"Trinomial probabilities (pu={pu:.4g}, pm={pm:.4g}, pd={pd:.4g}) "
            f"outside (0,1): dt = {dt:.6g} too large relative to sigma = "
            f"{sigma}; increase steps."
        )
    disc = math.exp(-r * dt)
    ln_s0 = math.log(S0)
    ln_u = sigma * math.sqrt(2.0 * dt)
    side = "low" if payoff.option_type is OptionType.PUT else "high"

    k = np.arange(2 * steps + 1)
    S_nodes = np.exp(ln_s0 + (k - steps) * ln_u)
    V = payoff.intrinsic(S_nodes).astype(float)
    levels: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    boundary: list[tuple[float, float]] = []
    for i in range(steps - 1, -1, -1):
        V = disc * (pu * V[2:] + pm * V[1:-1] + pd * V[:-2])
        kk = np.arange(2 * i + 1)
        Si = np.exp(ln_s0 + (kk - i) * ln_u)
        if american:
            cont = V
            h = payoff.intrinsic(Si)
            if return_boundary and i >= 1:
                pt = _boundary_crossing(Si, cont, h, side)
                if pt is not None:
                    boundary.append((i * dt, pt))
            V = np.maximum(h, cont)  # Snell envelope -- see binomial comment
        if i <= 1:
            levels[i] = (Si, V.copy())

    V0 = float(V[0])
    greeks: dict[str, float] = {}
    if 1 in levels:
        S1, V1 = levels[1]
        greeks["delta"] = float((V1[2] - V1[0]) / (S1[2] - S1[0]))
        h1, h2 = S1[2] - S1[1], S1[1] - S1[0]
        greeks["gamma"] = float(
            ((V1[2] - V1[1]) / h1 - (V1[1] - V1[0]) / h2) / (0.5 * (S1[2] - S1[0]))
        )
        greeks["theta"] = float((V1[1] - V0) / dt)  # middle node is S0
    out = {"price": V0, "greeks": greeks,
           "diagnostics": {"method": "trinomial", "steps": steps,
                           "pu": pu, "pm": pm, "pd": pd},
           "boundary": None}
    if return_boundary and american:
        boundary.sort(key=lambda x: x[0])
        tb = _terminal_boundary(payoff.strike, r, q, payoff.option_type)
        ts = [b[0] for b in boundary]; ss = [b[1] for b in boundary]
        if tb is not None:
            ts.append(T); ss.append(tb)
        out["boundary"] = (np.asarray(ts), np.asarray(ss))
    return out


# --------------------------------------------------------------------------- #
# Richardson extrapolation
# --------------------------------------------------------------------------- #
def richardson(price_at_steps: Callable[[int], float], steps: int) -> float:
    """2 V(2N) - V(N): cancels a smooth leading O(1/N) error term.

    Rigorous for CRR European (error expansion V(N) = V + c/N + O(1/N^2));
    for American options the exercise-boundary kink pollutes the expansion
    and the improvement, while usually large, is not guaranteed -- shown
    empirically in the convergence study rather than assumed.
    """
    return 2.0 * price_at_steps(2 * steps) - price_at_steps(steps)
