"""Implied volatility (Part 1).

Strategy
--------
1. **No-arbitrage bounds first.** The BSM map sigma -> price is a strictly
   increasing bijection from (0, inf) onto the OPEN interval

       call: ( max(S e^{-qT} - K e^{-rT}, 0),  S e^{-qT} )
       put : ( max(K e^{-rT} - S e^{-qT}, 0),  K e^{-rT} )

   A quote outside the closed interval is an arbitrage, not a data point:
   we raise ArbitrageViolationError LOUDLY with the bounds in the message.
   A quote exactly at the lower bound is reproduced by sigma = 0 and we
   return 0.0. A quote at the upper bound corresponds to sigma = +inf and
   is also rejected.

2. **Newton-Raphson** seeded with Brenner-Subrahmanyam (1988)

       sigma_0 ~ sqrt(2 pi / T) * price / S,

   which comes from inverting the ATM expansion C_ATM ~ S sigma sqrt(T/2pi).
   Newton on a convex-ish, monotone function with analytic vega converges
   quadratically near the root -- typically 3-6 iterations.

3. **Brent fallback.** Newton fails exactly where vega ~ 0: deep OTM/ITM,
   short expiry. There the objective is a flat shelf and Newton's step
   |f/vega| explodes or oscillates. Any of
       * vega below 1e-12,
       * an iterate escaping (1e-12, 10),
       * non-finite values,
       * iteration budget exhausted
   triggers bisection-safeguarded Brent on a bracket [1e-12, hi], with hi
   doubled (up to 64) until f(hi) > 0. The bracket is guaranteed to exist
   because the quote passed the bounds check. Brent is derivative-free and
   globally convergent on a bracket -- slow but unconditionally robust.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from ..types import ArbitrageViolationError, ConvergenceError, InputValidationError, OptionType
from .black_scholes import bs_greeks, bs_price

__all__ = ["implied_vol", "no_arbitrage_bounds"]

_SIGMA_LO = 1e-12
_SIGMA_HI_START = 4.0
_SIGMA_HI_MAX = 64.0


def no_arbitrage_bounds(
    S: float, K: float, T: float, r: float, q: float,
    option_type: OptionType | str,
) -> tuple[float, float]:
    """(lower, upper) static bounds for a European option price."""
    ot = OptionType(option_type)
    dfq, dfr = math.exp(-q * T), math.exp(-r * T)
    if ot is OptionType.CALL:
        return max(S * dfq - K * dfr, 0.0), S * dfq
    return max(K * dfr - S * dfq, 0.0), K * dfr


def implied_vol(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: OptionType | str = OptionType.CALL,
    tol: float = 1e-12,
    max_iter: int = 60,
) -> float:
    """Invert BSM for sigma. Raises ArbitrageViolationError outside bounds."""
    ot = OptionType(option_type)
    if not (T > 0 and math.isfinite(T)):
        raise InputValidationError(f"implied vol needs T > 0, got {T}")
    if not (S > 0 and K > 0):
        raise InputValidationError("S and K must be > 0")
    if not math.isfinite(price):
        raise InputValidationError(f"price must be finite, got {price}")

    lower, upper = no_arbitrage_bounds(S, K, T, r, q, ot)
    # Absolute tolerance for the boundary tests, scaled to contract size.
    eps = 1e-12 * max(1.0, S, K)
    if price < lower - eps or price > upper + eps:
        raise ArbitrageViolationError(
            f"{ot.value} price {price} violates static no-arbitrage bounds "
            f"[{lower:.12g}, {upper:.12g}] (S={S}, K={K}, T={T}, r={r}, q={q}). "
            "No implied volatility exists for this quote."
        )
    if price <= lower + eps:
        # Exactly the intrinsic-on-the-forward value: sigma = 0 reproduces it.
        return 0.0
    if price >= upper - eps:
        raise ArbitrageViolationError(
            f"{ot.value} price {price} sits at the sigma -> infinity bound "
            f"{upper:.12g}; implied volatility is unbounded."
        )

    def f(sig: float) -> float:
        return bs_price(S, K, T, r, q, sig, ot) - price

    # ---- Newton with Brenner-Subrahmanyam seed -----------------------------
    sigma = math.sqrt(2.0 * math.pi / T) * price / S
    sigma = min(max(sigma, 1e-4), 5.0)  # clamp the seed to sanity
    newton_ok = False
    for _ in range(max_iter):
        diff = f(sigma)
        if abs(diff) < tol * max(1.0, price):
            newton_ok = True
            break
        vega = bs_greeks(S, K, T, r, q, sigma, ot)["vega"]
        if not math.isfinite(vega) or vega < 1e-12:
            break  # flat shelf -> Newton step meaningless -> Brent
        step = diff / vega
        new_sigma = sigma - step
        if not math.isfinite(new_sigma) or not (_SIGMA_LO < new_sigma < 10.0):
            break  # diverging -> Brent
        if abs(new_sigma - sigma) < 1e-16:
            sigma = new_sigma
            newton_ok = True
            break
        sigma = new_sigma
    if newton_ok and abs(f(sigma)) < 1e-8 * max(1.0, price):
        return float(sigma)

    # ---- Brent fallback ----------------------------------------------------
    lo = _SIGMA_LO
    hi = _SIGMA_HI_START
    f_lo = f(lo)  # ~ lower - price < 0 by the bounds check above
    if f_lo > 0:  # pathological roundoff at the boundary
        return 0.0
    while f(hi) < 0.0:
        hi *= 2.0
        if hi > _SIGMA_HI_MAX:
            raise ConvergenceError(
                f"implied_vol: could not bracket a root up to sigma={_SIGMA_HI_MAX} "
                f"(price={price}, bounds=[{lower}, {upper}])."
            )
    root = brentq(f, lo, hi, xtol=1e-14, rtol=8.9e-16, maxiter=200)
    return float(root)
