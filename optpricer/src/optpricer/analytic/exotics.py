"""Closed forms for exotics under GBM (Part 5).

* Discrete geometric-average Asian option -- exact lognormal formula. Its
  main job here is to serve as a *control variate* for the arithmetic Asian
  (the classic Kemna-Vorst trick, discrete-monitoring version), so the
  monitoring grid must match the MC grid exactly.
* Continuously monitored down-and-in/out call (Reiner-Rubinstein 1991,
  the case H <= min(S, K)), plus the trivial knocked-in/out cases.
* Broadie-Glasserman-Kou (1997) continuity correction mapping a DISCRETELY
  monitored barrier to an effective continuous one:
      H_eff = H * exp(+/- beta * sigma * sqrt(T/m)),   beta = 0.5826...,
  + for up-barriers, - for down-barriers, m = number of monitoring dates.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from ..types import InputValidationError, OptionType
from .black_scholes import bs_price

__all__ = [
    "geometric_asian_price",
    "barrier_price",
    "bgk_adjusted_barrier",
    "BGK_BETA",
]

#: -zeta(1/2)/sqrt(2*pi), the Broadie-Glasserman-Kou constant.
BGK_BETA = 0.5825971579390107


def geometric_asian_price(
    S: float, K: float, T: float, r: float, q: float, sigma: float,
    n_monitors: int, option_type: OptionType | str = OptionType.CALL,
) -> float:
    """Exact price of a DISCRETE geometric-average Asian option.

    Averaging dates t_i = i*T/n, i = 1..n (t0 excluded). With
    G = (prod_i S_{t_i})^{1/n}, ln G is Gaussian:

        ln G ~ N(mu_G, sig_G^2)
        mu_G    = ln S0 + (r - q - sigma^2/2) * dt * (n+1)/2
        sig_G^2 = sigma^2 * dt * (n+1)(2n+1) / (6n)

    Derivation of the variance: ln G = ln S0 + (1/n) sum_i [ (r-q-s^2/2) t_i
    + sigma W(t_i) ]; Var[(1/n) sum sigma W(t_i)] = (sigma^2/n^2)
    sum_{i,j} min(t_i,t_j) = (sigma^2 dt/n^2) * n(n+1)(2n+1)/6 using
    sum_{i,j<=n} min(i,j) = n(n+1)(2n+1)/6.

    A lognormal 'asset' with those moments prices like Black-Scholes:
        call = e^{-rT} [ e^{mu_G + sig_G^2/2} N(d1) - K N(d2) ],
        d1 = (mu_G + sig_G^2 - ln K)/sig_G,  d2 = d1 - sig_G.
    """
    ot = OptionType(option_type)
    if n_monitors < 1:
        raise InputValidationError("n_monitors must be >= 1")
    if sigma <= 0 or T <= 0:
        raise InputValidationError("geometric Asian formula needs sigma > 0, T > 0")
    n = n_monitors
    dt = T / n
    mu_g = math.log(S) + (r - q - 0.5 * sigma * sigma) * dt * (n + 1) / 2.0
    sig_g2 = sigma * sigma * dt * (n + 1) * (2 * n + 1) / (6.0 * n)
    sig_g = math.sqrt(sig_g2)
    d1 = (mu_g + sig_g2 - math.log(K)) / sig_g
    d2 = d1 - sig_g
    fwd_g = math.exp(mu_g + 0.5 * sig_g2)
    disc = math.exp(-r * T)
    if ot is OptionType.CALL:
        return disc * (fwd_g * ndtr(d1) - K * ndtr(d2))
    return disc * (K * ndtr(-d2) - fwd_g * ndtr(-d1))


def bgk_adjusted_barrier(H: float, sigma: float, T: float, n_monitors: int,
                         direction: str) -> float:
    """BGK effective continuous barrier for a discretely monitored one.

    direction: 'down' (barrier below spot) or 'up'. A discrete monitor misses
    excursions between dates, so the discrete knock-out is WORTH MORE than the
    continuous one; shifting the barrier away from the spot by
    beta*sigma*sqrt(dt) makes the continuous formula match the discrete price
    to o(1/sqrt(m)). Valid for equidistant monitoring only.
    """
    if direction not in ("down", "up"):
        raise InputValidationError("direction must be 'down' or 'up'")
    shift = BGK_BETA * sigma * math.sqrt(T / n_monitors)
    return H * math.exp(-shift if direction == "down" else +shift)


def barrier_price(
    S: float, K: float, T: float, r: float, q: float, sigma: float,
    H: float, barrier_type: str,
    option_type: OptionType | str = OptionType.CALL,
) -> float:
    """Continuously monitored barrier option (Reiner-Rubinstein).

    Implemented analytically: down-and-out / down-and-in CALL with
    H <= min(S, K), plus the degenerate cases:
      * H >= S : a down barrier at/above spot is already touched ->
                 down-and-in == vanilla, down-and-out == 0.
    Everything else (up barriers, barrier puts, H > K) is intentionally left
    to Monte Carlo -- the RR formula zoo is large and each branch needs its
    own validation; the MC engine covers them all uniformly.

    Formula (H <= min(S, K)), lambda = (r - q + sigma^2/2)/sigma^2,
    y = ln(H^2/(S K)) / (sigma sqrt T) + lambda sigma sqrt T:

        c_di = S e^{-qT} (H/S)^{2 lambda} N(y)
               - K e^{-rT} (H/S)^{2 lambda - 2} N(y - sigma sqrt T)
        c_do = c_vanilla - c_di          (in-out parity, exact)
    """
    ot = OptionType(option_type)
    bt = barrier_type.lower().replace("_", "-")
    if bt not in ("down-and-out", "down-and-in"):
        raise NotImplementedError(
            f"Closed form implemented for down-and-out/in calls only, got "
            f"{barrier_type!r}. Use the Monte Carlo engine for other flavours."
        )
    if ot is not OptionType.CALL:
        raise NotImplementedError(
            "Closed form implemented for CALLS only; price barrier puts by MC."
        )
    if H >= S:
        vanilla = bs_price(S, K, T, r, q, sigma, ot)
        return vanilla if bt == "down-and-in" else 0.0
    if H > K:
        raise NotImplementedError(
            "Reiner-Rubinstein branch for H > K not implemented; use MC."
        )
    if sigma <= 0 or T <= 0:
        raise InputValidationError("barrier formula needs sigma > 0, T > 0")

    vol_t = sigma * math.sqrt(T)
    lam = (r - q + 0.5 * sigma * sigma) / (sigma * sigma)
    y = math.log(H * H / (S * K)) / vol_t + lam * vol_t
    hs = H / S
    c_di = (S * math.exp(-q * T) * hs ** (2.0 * lam) * ndtr(y)
            - K * math.exp(-r * T) * hs ** (2.0 * lam - 2.0) * ndtr(y - vol_t))
    if bt == "down-and-in":
        return max(c_di, 0.0)
    vanilla = bs_price(S, K, T, r, q, sigma, ot)
    return max(vanilla - c_di, 0.0)
