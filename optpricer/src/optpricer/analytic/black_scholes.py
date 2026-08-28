"""Black-Scholes-Merton analytics (Part 1).

Model: risk-neutral GBM with continuous dividend yield q,
    dS = (r - q) S dt + sigma S dW.

    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)
    C  = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    P  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

Numerical-stability policy (Part 6):
* T -> 0 and sigma -> 0 are handled as EXPLICIT limiting cases, never as
  division-by-zero accidents. In both limits the option is a deterministic
  claim on the forward: value = df_r * max(sign * (F - K), 0) with
  F = S e^{(r-q)T} (and F = S when T = 0).
* Deep OTM: C = S e^{-qT} N(d1) - K e^{-rT} N(d2) subtracts two nearly equal
  tiny numbers -> catastrophic cancellation. When both tail probabilities are
  small we switch to log space using scipy.special.log_ndtr:
      C = exp(a1) * (-expm1(a2 - a1)),  a1 = ln S - qT + log_ndtr(d1),
                                        a2 = ln K - rT + log_ndtr(d2).
  expm1 keeps full relative precision in the near-cancelling difference, and
  log_ndtr never underflows where ndtr would.
* Everything is vectorized over numpy arrays; scalars in -> scalars out.

Theta convention: theta = dV/dt (calendar decay, value LOST per unit time is
-theta... no: theta as reported here is dV/dt, typically negative for long
options). Divide by 365 for a per-calendar-day number.

Charm convention: charm = d(delta)/dt = -d(delta)/dT.
"""
from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr, ndtr

from ..types import InputValidationError, OptionType

__all__ = [
    "bs_price",
    "bs_greeks",
    "black76_price",
    "black76_greeks",
    "norm_pdf",
]

_SQRT_2PI = np.sqrt(2.0 * np.pi)
# Below this, treat sigma*sqrt(T) as the deterministic limit.
_TINY_VOLT = 1e-12
# When min(d for the two CDFs) < this, use the log-space branch. ndtr is still
# accurate here, but the *difference* of the two terms starts losing digits.
_LOG_BRANCH_D = -10.0


def norm_pdf(x: np.ndarray | float) -> np.ndarray | float:
    return np.exp(-0.5 * np.square(x)) / _SQRT_2PI


def _validate_common(S, K, T, sigma) -> None:
    S, K, T, sigma = (np.asarray(v, dtype=float) for v in (S, K, T, sigma))
    for name, v, allow_zero in (("S", S, False), ("K", K, False),
                                ("T", T, True), ("sigma", sigma, True)):
        if not np.all(np.isfinite(v)):
            raise InputValidationError(f"{name} contains non-finite values")
        if allow_zero:
            if np.any(v < 0):
                raise InputValidationError(f"{name} must be >= 0 (limits T->0, "
                                           f"sigma->0 are handled explicitly)")
        elif np.any(v <= 0):
            raise InputValidationError(f"{name} must be > 0, got {v}")


def _d1_d2(S, K, T, r, q, sigma):
    """d1, d2 with the degenerate volT -> 0 case mapped to +/- inf.

    +/- inf is the honest limit: N(+inf)=1, N(-inf)=0, and downstream formulas
    then reproduce the deterministic-forward payoff exactly. numpy's ndtr and
    norm_pdf both handle inf without NaN.
    """
    volT = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / volT
        d2 = d1 - volT
    degenerate = volT < _TINY_VOLT
    if np.any(degenerate):
        # Sign of the *forward* moneyness decides which side of the step we
        # land on. F = S e^{(r-q)T}; ln(F/K) = ln(S/K) + (r-q)T.
        fwd_lm = np.log(S / K) + (r - q) * T
        step = np.where(fwd_lm > 0, np.inf, np.where(fwd_lm < 0, -np.inf, 0.0))
        d1 = np.where(degenerate, step, d1)
        d2 = np.where(degenerate, step, d2)
    return d1, d2, volT


def _price_from_d(S, K, T, r, q, d1, d2, sign):
    """Price from d1/d2 with a log-space branch for the deep tails.

    sign = +1 call, -1 put. Both branches compute
        sign * (S e^{-qT} N(sign*d1) - K e^{-rT} N(sign*d2))  ... written as
        call: S e^{-qT}N(d1) - K e^{-rT}N(d2)
        put : K e^{-rT}N(-d2) - S e^{-qT}N(-d1)
    """
    dfq = np.exp(-q * T)
    dfr = np.exp(-r * T)
    if sign == 1:
        lead, sub = S * dfq * ndtr(d1), K * dfr * ndtr(d2)
        dlead, dsub = d1, d2
        llead = np.log(S) - q * T
        lsub = np.log(K) - r * T
    else:
        lead, sub = K * dfr * ndtr(-d2), S * dfq * ndtr(-d1)
        dlead, dsub = -d2, -d1
        llead = np.log(K) - r * T
        lsub = np.log(S) - q * T
    plain = lead - sub

    # Deep-tail branch: both N(.) tiny -> compute in log space.
    tail = np.minimum(dlead, dsub) < _LOG_BRANCH_D
    if np.any(tail):
        with np.errstate(over="ignore", invalid="ignore"):
            a1 = llead + log_ndtr(dlead)
            a2 = lsub + log_ndtr(dsub)
            # value = e^{a1} - e^{a2} = e^{a1} (1 - e^{a2-a1}); a2 < a1 always
            # for an option with positive value (it IS the option value).
            # a1 = -inf means the lead term is exactly zero (T=0 / sigma=0
            # OTM, d = -inf); guard the (-inf) - (-inf) = NaN there: the
            # option is worthless and exp(a1) = 0 carries the day.
            diff = np.where(np.isneginf(a1), 0.0, np.minimum(a2 - a1, 0.0))
            safe = np.exp(a1) * (-np.expm1(diff))
        plain = np.where(tail, safe, plain)
    # Floor at 0: roundoff can produce -1e-17 for worthless options.
    return np.maximum(plain, 0.0)


def bs_price(
    S, K, T, r, q=0.0, sigma=0.0, option_type: OptionType | str = OptionType.CALL
):
    """Black-Scholes-Merton price of a European call/put. Vectorized.

    Edge cases (all NaN-free, tested explicitly):
      T = 0      -> intrinsic max(sign*(S-K), 0)
      sigma = 0  -> e^{-rT} max(sign*(F-K), 0), F = S e^{(r-q)T}
      deep ITM   -> converges to S e^{-qT} - K e^{-rT} (call) via ndtr -> 1
      deep OTM   -> log-space branch avoids catastrophic cancellation
    """
    _validate_common(S, K, T, sigma)
    ot = OptionType(option_type)
    S, K, T, r, q, sigma = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (S, K, T, r, q, sigma))
    )
    d1, d2, _ = _d1_d2(S, K, T, r, q, sigma)
    out = _price_from_d(S, K, T, r, q, d1, d2, ot.sign)
    return out if out.ndim else float(out)


# --------------------------------------------------------------------------- #
# Greeks - all closed form. Derivations sketched inline; full derivations in
# README.md. NONE of these are finite differences.
# --------------------------------------------------------------------------- #
def bs_greeks(
    S, K, T, r, q=0.0, sigma=0.0, option_type: OptionType | str = OptionType.CALL
) -> dict[str, np.ndarray | float]:
    """All first-order Greeks plus vanna, volga, charm, speed.

    Key identity used throughout (verify by expanding phi and using
    d1^2 - d2^2 = (d1-d2)(d1+d2) = sigma sqrt(T) * (2 ln(S/K)/(sigma sqrt T) + ...)):

        S e^{-qT} phi(d1) = K e^{-rT} phi(d2)                            (*)

    First order
    -----------
    delta_c = e^{-qT} N(d1)                    [dC/dS; the N'(.) terms cancel via (*)]
    delta_p = -e^{-qT} N(-d1)
    gamma   = e^{-qT} phi(d1) / (S sigma sqrt(T))          [same for call/put]
    vega    = S e^{-qT} phi(d1) sqrt(T)                    [dV/dsigma, per 1.0 vol]
    theta_c = -S e^{-qT} phi(d1) sigma/(2 sqrt T) + q S e^{-qT} N(d1)
              - r K e^{-rT} N(d2)                          [dV/dt = -dV/dT]
    theta_p = -S e^{-qT} phi(d1) sigma/(2 sqrt T) - q S e^{-qT} N(-d1)
              + r K e^{-rT} N(-d2)
    rho_c   =  K T e^{-rT} N(d2);   rho_p = -K T e^{-rT} N(-d2)

    Second order (derived, not guessed)
    -----------------------------------
    vanna = d(delta)/d(sigma) = d(vega)/dS.
        d(vega)/dS = e^{-qT} sqrt(T) [phi(d1) + S phi'(d1) dd1/dS]
                   = e^{-qT} sqrt(T) phi(d1) [1 - d1/(sigma sqrt T)]
                   = -e^{-qT} phi(d1) d2 / sigma
        (using phi' = -x phi and sqrt(T) - d1/sigma = -d2/sigma since
         d1 = d2 + sigma sqrt T). Same for call and put.

    volga = d(vega)/d(sigma) = vega * d1 d2 / sigma.
        vega = S e^{-qT} phi(d1) sqrt T; only phi(d1) depends on sigma:
        d phi(d1)/d sigma = -d1 phi(d1) dd1/dsigma, and dd1/dsigma =
        -d2/sigma (differentiate d1 = m/(sigma sqrt T) + (r-q) sqrt T/sigma
        + sigma sqrt T / 2 => dd1/dsigma = -m/(sigma^2 sqrt T) - (r-q) sqrt T
        /sigma^2 + sqrt T /2 = -(d1)/sigma + sqrt T = -d2/sigma... careful:
        -(d1 - sigma sqrt T)/sigma = -d2/sigma). Hence
        dvega/dsigma = vega * d1 d2 / sigma.

    charm = d(delta)/dt = -d(delta)/dT.
        For the call, delta = e^{-qT} N(d1):
        d(delta)/dT = -q e^{-qT} N(d1) + e^{-qT} phi(d1) * dd1/dT with
        dd1/dT = (2(r-q)T - d2 sigma sqrt T) / (2 T sigma sqrt T)
        (differentiate d1 = m/(sigma sqrt T) + (r-q+sigma^2/2) sqrt T/sigma
         term by term and recombine using d2). Therefore
        charm_c = q e^{-qT} N(d1)
                  - e^{-qT} phi(d1) (2(r-q)T - d2 sigma sqrt T)/(2 T sigma sqrt T)
        charm_p = charm_c - q e^{-qT}      [since delta_p = delta_c - e^{-qT}]

    speed = d(gamma)/dS = -(gamma/S) (1 + d1/(sigma sqrt T)).
        gamma = e^{-qT} phi(d1)/(S sigma sqrt T); product rule with
        d phi(d1)/dS = -d1 phi(d1)/(S sigma sqrt T).

    Degenerate limits (volT ~ 0): delta -> e^{-qT} * step(F-K) (0.5 at F=K);
    gamma, vega, vanna, volga, speed -> 0 (they concentrate onto a Dirac mass
    at F = K, which has measure zero; we return the a.e. limit and document
    that AT the kink the true second-order sensitivities are infinite);
    theta -> pure carry; rho -> discounting effect on the sure payoff.
    """
    _validate_common(S, K, T, sigma)
    ot = OptionType(option_type)
    sgn = ot.sign
    S, K, T, r, q, sigma = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (S, K, T, r, q, sigma))
    )
    d1, d2, volT = _d1_d2(S, K, T, r, q, sigma)
    dfq, dfr = np.exp(-q * T), np.exp(-r * T)
    sqT = np.sqrt(T)
    pdf1 = norm_pdf(d1)  # phi(+/-inf) = 0, no NaN
    Nd1, Nd2 = ndtr(d1), ndtr(d2)
    Nmd1, Nmd2 = ndtr(-d1), ndtr(-d2)

    degenerate = volT < _TINY_VOLT

    with np.errstate(divide="ignore", invalid="ignore"):
        if sgn == 1:
            delta = dfq * Nd1
            theta = (-S * dfq * pdf1 * sigma / (2.0 * sqT)
                     + q * S * dfq * Nd1 - r * K * dfr * Nd2)
            rho = K * T * dfr * Nd2
            charm = (q * dfq * Nd1
                     - dfq * pdf1 * (2 * (r - q) * T - d2 * volT) / (2 * T * volT))
        else:
            delta = -dfq * Nmd1
            theta = (-S * dfq * pdf1 * sigma / (2.0 * sqT)
                     - q * S * dfq * Nmd1 + r * K * dfr * Nmd2)
            rho = -K * T * dfr * Nmd2
            charm = (-q * dfq * Nmd1
                     - dfq * pdf1 * (2 * (r - q) * T - d2 * volT) / (2 * T * volT))
        gamma = dfq * pdf1 / (S * volT)
        vega = S * dfq * pdf1 * sqT
        vanna = -dfq * pdf1 * d2 / sigma
        volga = vega * d1 * d2 / sigma
        speed = -(gamma / S) * (1.0 + d1 / volT)

    if np.any(degenerate):
        # a.e. limits; see docstring. theta in the limit is the decay of the
        # discounted forward intrinsic: V = dfr*(sign*(F-K))^+, F = S e^{(r-q)T}.
        F = S * np.exp((r - q) * T)
        itm = sgn * (F - K) > 0
        atm = F == K
        step = np.where(itm, 1.0, np.where(atm, 0.5, 0.0))
        delta = np.where(degenerate, sgn * dfq * step, delta)
        zero = np.zeros_like(delta)
        gamma = np.where(degenerate, zero, gamma)
        vega = np.where(degenerate, zero, vega)
        vanna = np.where(degenerate, zero, vanna)
        volga = np.where(degenerate, zero, volga)
        speed = np.where(degenerate, zero, speed)
        charm = np.where(degenerate, zero, charm)
        # dV/dt of dfr*(sign(F-K))^+ where ITM: sign*(qF... ) compute directly:
        # V(t) = e^{-r(T-t)} sign (S e^{(r-q)(T-t)} - K) on the ITM branch
        #      = sign(S e^{-q tau} - K e^{-r tau}), tau = T - t
        # dV/dt = -dV/dtau = sign(q S e^{-q tau} - r K e^{-r tau})
        theta_lim = np.where(itm, sgn * (q * S * dfq - r * K * dfr), 0.0)
        theta = np.where(degenerate, theta_lim, theta)
        rho_lim = np.where(itm, sgn * K * T * dfr, 0.0)
        rho = np.where(degenerate, rho_lim, rho)

    out = {
        "delta": delta, "gamma": gamma, "vega": vega, "theta": theta,
        "rho": rho, "vanna": vanna, "volga": volga, "charm": charm,
        "speed": speed,
    }
    if delta.ndim == 0:
        out = {k: float(v) for k, v in out.items()}
    return out


# --------------------------------------------------------------------------- #
# Black-76: options on futures/forwards.
# --------------------------------------------------------------------------- #
def black76_price(F, K, T, r, sigma, option_type: OptionType | str = OptionType.CALL):
    """Black (1976) price for an option on a futures price F.

    Under the risk-neutral measure a futures price is driftless:
    dF = sigma F dW. That is exactly BSM with the 'carry' (r - q) forced to
    zero, i.e. q = r; everything (price, all Greeks w.r.t. F) follows from the
    BSM machinery with S -> F, q -> r:

        c = e^{-rT} [F N(d1) - K N(d2)],  d1 = [ln(F/K) + sigma^2 T/2]/(sigma sqrt T)
    """
    return bs_price(F, K, T, r, q=r, sigma=sigma, option_type=option_type)


def black76_greeks(F, K, T, r, sigma, option_type: OptionType | str = OptionType.CALL):
    """Greeks of Black-76 w.r.t. the futures price F (q = r reduction).

    Note rho: the BSM rho with q = r captures only the explicit e^{-rT}N(d2)
    discounting channel via K; the full dV/dr for Black-76 is -T * price
    (discounting is the ONLY r-dependence since q = r kills the drift).
    We therefore override rho = -T * price and document it.
    """
    g = bs_greeks(F, K, T, r, q=r, sigma=sigma, option_type=option_type)
    p = black76_price(F, K, T, r, sigma, option_type)
    g["rho"] = -np.asarray(T, dtype=float) * np.asarray(p)
    if np.ndim(g["delta"]) == 0:
        g["rho"] = float(g["rho"])
    return g
