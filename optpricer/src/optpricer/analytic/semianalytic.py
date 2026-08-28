"""Semi-analytical prices: Heston (characteristic function) and Merton
jump-diffusion (Poisson-weighted Black-Scholes series). Part 5.

Heston
------
Risk-neutral dynamics
    dS = (r - q) S dt + sqrt(v) S dW_S
    dv = kappa (theta - v) dt + xi sqrt(v) dW_v,   d<W_S, W_v> = rho dt.

Characteristic function of ln S_T in the **Albrecher et al. / Gatheral
"little Heston trap"** formulation. Heston's original 1993 form contains
G(u) = (1 - g1 e^{+dT}) / (1 - g1) whose complex logarithm crosses the
principal branch cut as u grows (for long maturities), producing wild
discontinuities in the integrand. Choosing the conjugate root, i.e. writing
everything in terms of g = (beta - d)/(beta + d) and e^{-dT}, keeps the log
argument in the right half plane for all u -- no branch tracking needed:

    beta = kappa - rho xi i u
    d    = sqrt(beta^2 + xi^2 (i u + u^2))
    g    = (beta - d) / (beta + d)
    C(u) = (kappa theta / xi^2) [ (beta - d) T - 2 ln( (1 - g e^{-dT}) / (1 - g) ) ]
    D(u) = (beta - d)/xi^2 * (1 - e^{-dT}) / (1 - g e^{-dT})
    psi(u) = exp( i u (ln S0 + (r - q) T) + C(u) + D(u) v0 )

Sanity identity (martingale property): psi(-i) = E[S_T] = S0 e^{(r-q)T}.
At u = -i: iu = 1, beta = kappa - rho xi, and iu + u^2 = 1 + (-i)^2 = 0, so
d = beta, g = 0, C = D = 0. This is asserted in the test suite.

Pricing (Gil-Pelaez inversion, "P1/P2" form):
    P2 = 1/2 + (1/pi) Int_0^inf Re[ e^{-iu ln K} psi(u)   / (i u) ] du
    P1 = 1/2 + (1/pi) Int_0^inf Re[ e^{-iu ln K} psi(u-i) / (i u psi(-i)) ] du
    C  = S e^{-qT} P1 - K e^{-rT} P2
P2 = Q(S_T > K); P1 is the same probability under the stock numeraire.
Integrands decay exponentially; scipy.integrate.quad on (0, inf) with a
generous subdivision limit handles them. Put by parity.

Merton jump-diffusion
---------------------
    dS/S = (r - q - lambda kbar) dt + sigma dW + (J - 1) dN,
    ln J ~ N(mu_j, sigma_j^2),  kbar = E[J] - 1 = e^{mu_j + sigma_j^2/2} - 1.

Conditioning on N_T = n jumps, ln S_T is Gaussian, so the price is a
Poisson-weighted sum of Black-Scholes prices (Merton 1976):

    price = sum_{n>=0} e^{-l'T} (l'T)^n / n! * BS(S, K, T, r_n, q, sigma_n)
    l' = lambda (1 + kbar)
    sigma_n^2 = sigma^2 + n sigma_j^2 / T
    r_n = r - lambda kbar + n ln(1 + kbar) / T,  ln(1+kbar) = mu_j + sigma_j^2/2

Truncation: we stop when the ACCUMULATED Poisson weight exceeds
1 - 1e-12 (and always after enough terms that the mode n ~ l'T has passed).
The tail error is bounded by (1 - cum_weight) * S e^{-qT}, since every BS
call/put price is bounded by its underlying leg; the bound is reported in
the returned diagnostics of the engine and documented here.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad

from ..types import InputValidationError, OptionType
from .black_scholes import bs_price

__all__ = ["heston_cf", "heston_price", "merton_price"]


# --------------------------------------------------------------------------- #
# Heston
# --------------------------------------------------------------------------- #
def heston_cf(u, S0, T, r, q, kappa, theta, xi, rho, v0):
    """psi(u) = E[exp(i u ln S_T)] -- little-trap formulation. Accepts complex u."""
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    beta = kappa - rho * xi * iu
    d = np.sqrt(beta * beta + xi * xi * (iu + u * u))
    g = (beta - d) / (beta + d)
    edt = np.exp(-d * T)
    log_ratio = np.log((1.0 - g * edt) / (1.0 - g))
    C = (kappa * theta / (xi * xi)) * ((beta - d) * T - 2.0 * log_ratio)
    D = (beta - d) / (xi * xi) * (1.0 - edt) / (1.0 - g * edt)
    x0 = math.log(S0) + (r - q) * T
    return np.exp(iu * x0 + C + D * v0)


def heston_price(
    S0: float, K: float, T: float, r: float, q: float,
    kappa: float, theta: float, xi: float, rho: float, v0: float,
    option_type: OptionType | str = OptionType.CALL,
    integration_limit: int = 250,
) -> float:
    """Semi-analytical Heston price via Gil-Pelaez P1/P2 inversion."""
    ot = OptionType(option_type)
    for name, val in (("kappa", kappa), ("theta", theta), ("xi", xi), ("v0", v0)):
        if val < 0:
            raise InputValidationError(f"Heston parameter {name} must be >= 0")
    if not (-1.0 <= rho <= 1.0):
        raise InputValidationError(f"rho must lie in [-1, 1], got {rho}")
    if T <= 0:
        raise InputValidationError("heston_price needs T > 0")

    lnK = math.log(K)
    fwd = S0 * math.exp((r - q) * T)  # = psi(-i), used to normalize P1

    def integrand_p2(u: float) -> float:
        u = max(u, 1e-14)
        val = np.exp(-1j * u * lnK) * heston_cf(u, S0, T, r, q,
                                                kappa, theta, xi, rho, v0)
        return float(np.real(val / (1j * u)))

    def integrand_p1(u: float) -> float:
        u = max(u, 1e-14)
        val = np.exp(-1j * u * lnK) * heston_cf(u - 1j, S0, T, r, q,
                                                kappa, theta, xi, rho, v0)
        return float(np.real(val / (1j * u * fwd)))

    i2, _ = quad(integrand_p2, 0.0, np.inf, limit=integration_limit)
    i1, _ = quad(integrand_p1, 0.0, np.inf, limit=integration_limit)
    P1 = 0.5 + i1 / math.pi
    P2 = 0.5 + i2 / math.pi
    call = S0 * math.exp(-q * T) * P1 - K * math.exp(-r * T) * P2
    if ot is OptionType.CALL:
        return max(call, 0.0)
    # put-call parity: P = C - S e^{-qT} + K e^{-rT}
    return max(call - S0 * math.exp(-q * T) + K * math.exp(-r * T), 0.0)


# --------------------------------------------------------------------------- #
# Merton jump-diffusion
# --------------------------------------------------------------------------- #
def merton_price(
    S0: float, K: float, T: float, r: float, q: float,
    sigma: float, lam: float, mu_j: float, sigma_j: float,
    option_type: OptionType | str = OptionType.CALL,
    weight_tol: float = 1e-12,
    max_terms: int = 400,
) -> tuple[float, dict]:
    """Merton (1976) closed form. Returns (price, diagnostics).

    diagnostics: {'n_terms', 'tail_weight', 'tail_bound'} where tail_bound =
    tail_weight * S0 e^{-qT} is a rigorous bound on the truncation error
    (each conditional BS price is <= its underlying leg S0 e^{-qT} for calls,
    <= K e^{-rT} for puts; we report the larger, conservative bound).
    """
    ot = OptionType(option_type)
    if lam < 0 or sigma_j < 0 or sigma < 0:
        raise InputValidationError("lambda, sigma, sigma_j must be >= 0")
    if lam == 0:
        return (
            float(bs_price(S0, K, T, r, q, sigma, ot)),
            {"n_terms": 1, "tail_weight": 0.0, "tail_bound": 0.0},
        )
    kbar = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    lam_p = lam * (1.0 + kbar)
    lt = lam_p * T
    log_w = -lt  # ln of Poisson weight, updated recursively: w_n = e^{-lt} lt^n/n!
    cum_w = 0.0
    total = 0.0
    n = 0
    while n < max_terms:
        w = math.exp(log_w)
        sigma_n = math.sqrt(sigma * sigma + n * sigma_j * sigma_j / T)
        r_n = r - lam * kbar + n * (mu_j + 0.5 * sigma_j * sigma_j) / T
        total += w * float(bs_price(S0, K, T, r_n, q, sigma_n, ot))
        cum_w += w
        n += 1
        # continue past the Poisson mode before allowing the tolerance to fire
        if cum_w >= 1.0 - weight_tol and n > lt:
            break
        log_w += math.log(lt) - math.log(n)
    tail_w = max(1.0 - cum_w, 0.0)
    bound_leg = max(S0 * math.exp(-q * T), K * math.exp(-r * T))
    return total, {"n_terms": n, "tail_weight": tail_w,
                   "tail_bound": tail_w * bound_leg}
