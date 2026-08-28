"""Monte Carlo Greeks for GBM European payoffs (Part 4): delta and vega by
pathwise differentiation, likelihood ratio, and common-random-number finite
differences. Exact single-step terminal sampling throughout (no time
discretization error in any estimator).

Pathwise (a.k.a. IPA)
---------------------
Differentiate the payoff along each path and swap E[] and d/dtheta:
    d/dS0 E[e^{-rT} f(S_T)] = E[e^{-rT} f'(S_T) dS_T/dS0],
legal iff f is Lipschitz (dominated convergence needs an integrable bound
on the difference quotients). For GBM, dS_T/dS0 = S_T/S0 and
dS_T/dsigma = S_T (ln(S_T/S0) - (r - q + sigma^2/2) T) / sigma
(differentiate S_T = S0 exp((r-q-s^2/2)T + s sqrt(T) Z) holding Z fixed and
eliminate Z). Vanilla call:
    delta_pw = e^{-rT} 1{S_T > K} S_T / S0        (low variance, the winner)
    vega_pw  = e^{-rT} 1{S_T > K} dS_T/dsigma
**Where it breaks**: DISCONTINUOUS payoffs. A digital pays 1{S_T > K};
its a.e. derivative is 0, so pathwise dutifully estimates delta = 0 --
precisely wrong, because the true delta lives entirely in the jump the
a.e. derivative cannot see. Same failure for barriers (the knock-out
indicator). The test suite demonstrates this, not just asserts it.

Likelihood ratio (score function)
---------------------------------
Differentiate the DENSITY instead of the payoff:
    d/dtheta E[f] = E[f * d(ln p_theta)/dtheta],
so f is never differentiated -- ANY measurable payoff works, digitals and
barriers included. For lognormal S_T with z = (ln(S_T/S0) - (r-q-s^2/2)T)
/ (s sqrt T):
    score_S0    = z / (S0 sigma sqrt(T))
    score_sigma = (z^2 - 1)/sigma - z sqrt(T)
(derived by differentiating ln p = -ln(S_T sigma sqrt(2 pi T)) - z^2/2).
**The price**: variance. The score multiplies the WHOLE payoff, not its
local slope, and blows up as sigma sqrt(T) -> 0 (the density spikes). Use
it when pathwise is illegal, not by default.

Finite differences with common random numbers
---------------------------------------------
Central difference (f(theta+h) - f(theta-h))/2h on SIMULATED prices. With
INDEPENDENT draws the estimator's variance is 2 Var[f]/(4 h^2 N): as you
shrink h to kill the O(h^2) bias, variance explodes as 1/h^2 -- unusable.
With COMMON random numbers (same Z in both runs), the two prices are
almost perfectly correlated; for Lipschitz payoffs the pathwise difference
f(theta+h; Z) - f(theta-h; Z) is itself O(h), so the variance of the
quotient stays O(1) as h -> 0. CRN is what turns FD from a trap into a
serviceable fallback -- with the honest caveat that for discontinuous
payoffs the O(h) pathwise-difference argument fails on the O(h)-probability
set of paths that straddle the kink, leaving a variance floor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from ..analytic.black_scholes import norm_pdf
from ..models import make_rng
from ..types import InputValidationError, OptionType

__all__ = ["mc_delta_vega", "digital_call_analytic", "GreekEstimate"]


@dataclass(frozen=True)
class GreekEstimate:
    value: float
    std_error: float

    def ci(self, z: float = 1.959963984540054) -> tuple[float, float]:
        return (self.value - z * self.std_error, self.value + z * self.std_error)


def digital_call_analytic(S0, K, T, r, q, sigma, cash: float = 1.0):
    """(price, delta) of a cash-or-nothing call -- the pathwise-failure demo's
    ground truth: price = cash e^{-rT} N(d2), delta = cash e^{-rT} phi(d2) /
    (S0 sigma sqrt(T))."""
    vol_t = sigma * math.sqrt(T)
    d2 = (math.log(S0 / K) + (r - q - 0.5 * sigma * sigma) * T) / vol_t
    disc = math.exp(-r * T)
    return cash * disc * float(ndtr(d2)), cash * disc * float(norm_pdf(d2)) / (S0 * vol_t)


def _terminal(S0, r, q, sigma, T, Z):
    return S0 * np.exp((r - q - 0.5 * sigma * sigma) * T + sigma * math.sqrt(T) * Z)


def _payoff(ST, K, option_type: OptionType, kind: str, cash: float):
    sgn = 1.0 if option_type is OptionType.CALL else -1.0
    if kind == "vanilla":
        return np.maximum(sgn * (ST - K), 0.0)
    if kind == "digital":
        return cash * (sgn * (ST - K) > 0).astype(float)
    raise InputValidationError(f"unknown payoff kind {kind!r}")


def _est(samples: np.ndarray) -> GreekEstimate:
    n = samples.size
    return GreekEstimate(float(samples.mean()),
                         float(samples.std(ddof=1) / math.sqrt(n)))


def mc_delta_vega(
    S0: float, K: float, T: float, r: float, q: float, sigma: float,
    option_type: OptionType | str = OptionType.CALL,
    method: str = "pathwise",
    payoff_kind: str = "vanilla",
    n_paths: int = 200_000,
    seed=None,
    fd_bump_rel: float = 1e-4,
    cash: float = 1.0,
) -> dict[str, GreekEstimate]:
    """Delta and vega with standard errors, by the chosen method.

    method: 'pathwise' | 'likelihood_ratio' | 'crn_fd'.
    payoff_kind: 'vanilla' | 'digital' (digital exists to demonstrate where
    pathwise breaks; its analytic truth is digital_call_analytic).
    """
    ot = OptionType(option_type)
    if sigma <= 0 or T <= 0:
        raise InputValidationError("mc greeks need sigma > 0 and T > 0")
    rng = make_rng(seed)
    Z = rng.standard_normal(n_paths)
    disc = math.exp(-r * T)
    vol_t = sigma * math.sqrt(T)
    method = method.lower()

    if method == "pathwise":
        ST = _terminal(S0, r, q, sigma, T, Z)
        sgn = 1.0 if ot is OptionType.CALL else -1.0
        if payoff_kind == "vanilla":
            active = (sgn * (ST - K) > 0).astype(float)
            dST_dS0 = ST / S0
            dST_dsig = ST * (np.log(ST / S0) - (r - q + 0.5 * sigma**2) * T) / sigma
            delta = _est(disc * sgn * active * dST_dS0)
            vega = _est(disc * sgn * active * dST_dsig)
        else:
            # The a.e. derivative of an indicator is 0. Pathwise returns an
            # (honestly computed) estimate of the WRONG quantity: 0. Kept on
            # purpose -- this is the documented failure mode, demonstrated
            # against digital_call_analytic in the tests.
            zeros = np.zeros(n_paths)
            delta = _est(zeros)
            vega = _est(zeros)
        return {"delta": delta, "vega": vega, "method": method}

    if method in ("likelihood_ratio", "lr"):
        ST = _terminal(S0, r, q, sigma, T, Z)
        f = disc * _payoff(ST, K, ot, payoff_kind, cash)
        z = (np.log(ST / S0) - (r - q - 0.5 * sigma**2) * T) / vol_t  # == Z
        score_s0 = z / (S0 * vol_t)
        score_sig = (z * z - 1.0) / sigma - z * math.sqrt(T)
        return {"delta": _est(f * score_s0), "vega": _est(f * score_sig),
                "method": "likelihood_ratio"}

    if method == "crn_fd":
        hS = fd_bump_rel * S0
        hs = fd_bump_rel * max(sigma, 1e-3)
        f_up = disc * _payoff(_terminal(S0 + hS, r, q, sigma, T, Z), K, ot,
                              payoff_kind, cash)
        f_dn = disc * _payoff(_terminal(S0 - hS, r, q, sigma, T, Z), K, ot,
                              payoff_kind, cash)
        delta = _est((f_up - f_dn) / (2.0 * hS))
        g_up = disc * _payoff(_terminal(S0, r, q, sigma + hs, T, Z), K, ot,
                              payoff_kind, cash)
        g_dn = disc * _payoff(_terminal(S0, r, q, sigma - hs, T, Z), K, ot,
                              payoff_kind, cash)
        vega = _est((g_up - g_dn) / (2.0 * hs))
        return {"delta": delta, "vega": vega, "method": "crn_fd",
                "bumps": (hS, hs)}

    raise InputValidationError(
        f"method must be 'pathwise', 'likelihood_ratio' or 'crn_fd', got {method!r}"
    )
