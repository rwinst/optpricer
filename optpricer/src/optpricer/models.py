"""Stochastic process models and path simulation (Parts 3 and 5).

The *process* abstraction: a frozen dataclass of dynamics parameters plus a
``sample_paths`` routine producing an (n_paths, n_steps+1) array of spot
prices on a given time grid. Payoffs (optpricer.payoffs) consume paths and
know nothing about processes; engines compose the two. Adding a payoff
touches zero code here; adding a process touches zero payoff code.

RNG policy (Part 6)
-------------------
All randomness flows through ``numpy.random.Generator`` seeded with PCG64,
never the legacy ``RandomState``:

* PCG64 has far better statistical quality than the legacy MT19937 (passes
  PractRand/TestU01 batteries where MT19937 shows lattice artifacts), a
  2^128 period, and is faster.
* ``SeedSequence.spawn`` gives provably independent child streams -- the
  correct way to parallelize Monte Carlo. With RandomState people seed
  workers with seed+i and pray; spawned PCG64 streams are guaranteed
  non-overlapping.
* Bit-reproducibility: the same (seed, n_paths, n_steps, flags) always
  produces the same paths, on any machine.

GBM: exact scheme
-----------------
    S_{t+dt} = S_t * exp[(r - q - sigma^2/2) dt + sigma sqrt(dt) Z]

This is the EXACT transition density of GBM, not an Euler approximation:
ln S is an arithmetic Brownian motion, so sampling its increments exactly
means ZERO discretization bias at any step size -- all MC error is purely
statistical. (For European payoffs one step to T suffices; path-dependent
payoffs dictate the grid.)

Heston: Andersen (2008) Quadratic-Exponential scheme
----------------------------------------------------
Naive (full-truncation) Euler on the CIR variance produces O(dt) bias that
is brutal precisely when you care (high xi, low v: the Feller condition
2 kappa theta > xi^2 violated -- v spends time at 0 where sqrt(v) Euler is
worst). QE instead moment-matches the exact noncentral-chi-square
transition of v:

  m  = theta + (v - theta) e^{-kappa dt}                    [exact mean]
  s2 = v xi^2 e^{-k dt}(1-e^{-k dt})/kappa
       + theta xi^2 (1-e^{-k dt})^2 / (2 kappa)             [exact variance]
  psi = s2 / m^2
  psi <= 1.5 (far from zero): v' = a (b + Z)^2, a quadratic in a Gaussian,
        with b^2 = 2/psi - 1 + sqrt(2/psi) sqrt(2/psi - 1), a = m/(1+b^2).
  psi > 1.5 (near zero):      v' = 0 with prob p, else exponential tail:
        p = (psi-1)/(psi+1), beta = (1-p)/m,
        v' = ln((1-p)/(1-U))/beta for U > p.
Both branches match the first two moments of the true transition; the
switching rule keeps each branch inside its domain of validity.

Log-price step (Andersen's central discretization, gamma1 = gamma2 = 1/2):
  x' = x + (r-q) dt + K0 + K1 v + K2 v' + sqrt(K3 v + K4 v') Z_s
  K0 = -rho kappa theta dt / xi
  K1 = gamma1 dt (kappa rho / xi - 1/2) - rho/xi
  K2 = gamma2 dt (kappa rho / xi - 1/2) + rho/xi
  K3 = gamma1 dt (1 - rho^2),   K4 = gamma2 dt (1 - rho^2)

Martingale correction (Andersen sec. 4.2, on by default): the discrete
scheme above does not price the forward exactly; replacing K0 by
  K0* = -ln E[e^{A v'} | v] - (K1 + K3/2) v,   A = K2 + K4/2,
restores E[S_{t+dt} | F_t] = S_t e^{(r-q) dt} EXACTLY per step. The
conditional moment generating function E[e^{A v'}] is known in closed form
for both QE branches:
  quadratic:   exp(A b^2 a / (1 - 2 A a)) / sqrt(1 - 2 A a),  needs A a < 1/2
  exponential: p + (1-p) beta / (beta - A),                   needs A < beta
Where the validity condition fails (rare, extreme parameters) we fall back
to the uncorrected K0 for those paths and count them in diagnostics.

Merton jump-diffusion: exact per-step sampling
----------------------------------------------
Conditional on the number of jumps n ~ Poisson(lambda dt) in a step, the
log-increment is Gaussian, so the step is sampled EXACTLY:
  ln S' = ln S + (r - q - sigma^2/2 - lambda kbar) dt + sigma sqrt(dt) Z1
          + n mu_j + sqrt(n) sigma_j Z2
No discretization bias, like GBM.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

from .types import InputValidationError

__all__ = ["GBM", "Heston", "Merton", "make_rng"]


def make_rng(seed=None) -> np.random.Generator:
    """PCG64 generator. Accepts None, int, SeedSequence, or a Generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.Generator(np.random.PCG64(seed))

def _validate_times(times) -> "np.ndarray":
    """Simulation grids must be 1-D, start at 0 (the valuation date), and be
    strictly increasing. Fail fast with the reason, per the Part 6 contract."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2:
        raise InputValidationError(
            "times must be a 1-D grid with at least 2 points: [0, ..., T]"
        )
    if times[0] != 0.0:
        raise InputValidationError(f"times[0] must be 0.0, got {times[0]}")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise InputValidationError("times must be finite and strictly increasing")
    return times



# --------------------------------------------------------------------------- #
# GBM
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class GBM:
    """Geometric Brownian motion with volatility sigma."""

    sigma: float

    def __post_init__(self) -> None:
        if not (self.sigma >= 0 and math.isfinite(self.sigma)):
            raise InputValidationError(f"sigma must be >= 0, got {self.sigma}")

    # -- simulation ---------------------------------------------------------
    def sample_paths(
        self, S0: float, r: float, q: float, times: np.ndarray,
        n_paths: int, rng: np.random.Generator, Z: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact GBM paths on ``times`` (times[0] == 0). Shape (n_paths, m+1).

        ``Z``: optional pre-drawn standard normals, shape (n_paths, m). Used
        by QMC (Sobol + Brownian bridge normals), common-random-number Greeks,
        and antithetic construction. When omitted, drawn from ``rng``.
        """
        times = _validate_times(times)
        dt = np.diff(times)
        m = dt.size
        if Z is None:
            Z = rng.standard_normal((n_paths, m))
        drift = (r - q - 0.5 * self.sigma**2) * dt          # (m,)
        vol = self.sigma * np.sqrt(dt)                      # (m,)
        log_incr = drift[None, :] + vol[None, :] * Z
        logS = math.log(S0) + np.cumsum(log_incr, axis=1)
        out = np.empty((n_paths, m + 1))
        out[:, 0] = S0
        out[:, 1:] = np.exp(logS)
        return out


# --------------------------------------------------------------------------- #
# Heston
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Heston:
    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float

    def __post_init__(self) -> None:
        for name in ("kappa", "theta", "xi", "v0"):
            v = getattr(self, name)
            if not (v >= 0 and math.isfinite(v)):
                raise InputValidationError(f"{name} must be >= 0, got {v}")
        if not (-1.0 <= self.rho <= 1.0):
            raise InputValidationError(f"rho must be in [-1, 1], got {self.rho}")
        if not self.feller_satisfied:
            warnings.warn(
                "Feller condition 2*kappa*theta > xi^2 violated; the variance "
                "process hits zero. QE handles this by design (its exponential "
                "branch has an atom at 0), but Euler-type schemes would not.",
                stacklevel=2,
            )

    @property
    def feller_satisfied(self) -> bool:
        """2 kappa theta > xi^2. QE is designed to work even when this FAILS;
        we surface it for diagnostics, not as an error."""
        return 2.0 * self.kappa * self.theta > self.xi**2

    def sample_paths(
        self, S0: float, r: float, q: float, times: np.ndarray,
        n_paths: int, rng: np.random.Generator,
        martingale_correction: bool = True,
        psi_c: float = 1.5,
        return_variance: bool = False,
    ):
        """Andersen QE paths. Returns S paths (and v paths if requested)."""
        times = _validate_times(times)
        dts = np.diff(times)
        m = dts.size
        kappa, theta, xi, rho, v0 = (self.kappa, self.theta, self.xi,
                                     self.rho, self.v0)
        if xi == 0.0:
            # Deterministic variance path: reduce to time-dependent GBM.
            return self._deterministic_vol_paths(S0, r, q, times, n_paths, rng,
                                                 return_variance)
        x = np.full(n_paths, math.log(S0))
        v = np.full(n_paths, v0)
        S_out = np.empty((n_paths, m + 1))
        S_out[:, 0] = S0
        if return_variance:
            v_out = np.empty((n_paths, m + 1))
            v_out[:, 0] = v0
        n_fallback = 0

        for k, dt in enumerate(dts):
            E = math.exp(-kappa * dt)
            c1 = xi * xi * E * (1.0 - E) / kappa if kappa > 0 else xi * xi * dt
            c2 = (theta * xi * xi * (1.0 - E) ** 2 / (2.0 * kappa)
                  if kappa > 0 else 0.0)
            g1 = g2 = 0.5
            K0 = -rho * kappa * theta * dt / xi
            K1 = g1 * dt * (kappa * rho / xi - 0.5) - rho / xi
            K2 = g2 * dt * (kappa * rho / xi - 0.5) + rho / xi
            K3 = g1 * dt * (1.0 - rho * rho)
            K4 = g2 * dt * (1.0 - rho * rho)
            A = K2 + 0.5 * K4

            mstep = theta + (v - theta) * E
            s2 = v * c1 + c2
            with np.errstate(divide="ignore", invalid="ignore"):
                psi = np.where(mstep > 0, s2 / np.maximum(mstep * mstep, 1e-300),
                               np.inf)

            Uv = rng.random(n_paths)
            Zs = ndtri(np.clip(rng.random(n_paths), 1e-16, 1.0 - 1e-16))
            v_new = np.zeros(n_paths)

            quad_mask = psi <= psi_c
            exp_mask = ~quad_mask

            # -- quadratic branch --------------------------------------------
            if np.any(quad_mask):
                pq = psi[quad_mask]
                inv2 = 2.0 / pq
                b2 = inv2 - 1.0 + np.sqrt(inv2) * np.sqrt(np.maximum(inv2 - 1.0, 0.0))
                a = mstep[quad_mask] / (1.0 + b2)
                Zv = ndtri(np.clip(Uv[quad_mask], 1e-16, 1.0 - 1e-16))
                v_new[quad_mask] = a * (np.sqrt(b2) + Zv) ** 2
            # -- exponential branch ------------------------------------------
            if np.any(exp_mask):
                pe = psi[exp_mask]
                p = (pe - 1.0) / (pe + 1.0)
                beta = (1.0 - p) / np.maximum(mstep[exp_mask], 1e-300)
                u = Uv[exp_mask]
                with np.errstate(divide="ignore"):
                    tail = np.log((1.0 - p) / np.maximum(1.0 - u, 1e-300)) / beta
                v_new[exp_mask] = np.where(u <= p, 0.0, tail)

            # -- drift term: martingale-corrected K0* or plain K0 -------------
            if martingale_correction:
                K0v = np.full(n_paths, K0)
                if np.any(quad_mask):
                    Aa = A * a  # a defined in quad branch
                    ok = Aa < 0.5 - 1e-12
                    lnM = np.where(
                        ok,
                        A * b2 * a / (1.0 - 2.0 * np.where(ok, Aa, 0.0))
                        - 0.5 * np.log1p(-2.0 * np.where(ok, Aa, 0.0)),
                        np.nan,
                    )
                    k0q = np.where(ok, -lnM - (K1 + 0.5 * K3) * v[quad_mask], K0)
                    n_fallback += int(np.sum(~ok))
                    K0v[quad_mask] = k0q
                if np.any(exp_mask):
                    ok = A < beta - 1e-12
                    M = np.where(ok, p + (1.0 - p) * beta / (beta - A), np.nan)
                    ok &= M > 0
                    k0e = np.where(ok, -np.log(np.where(ok, M, 1.0))
                                   - (K1 + 0.5 * K3) * v[exp_mask], K0)
                    n_fallback += int(np.sum(~ok))
                    K0v[exp_mask] = k0e
                drift_term = K0v
            else:
                drift_term = K0

            var_term = K3 * v + K4 * v_new
            x = (x + (r - q) * dt + drift_term + K1 * v + K2 * v_new
                 + np.sqrt(np.maximum(var_term, 0.0)) * Zs)
            v = v_new
            S_out[:, k + 1] = np.exp(x)
            if return_variance:
                v_out[:, k + 1] = v

        self_diag = {"qe_mc_fallback_steps": n_fallback}
        if return_variance:
            return S_out, v_out, self_diag
        return S_out

    def _deterministic_vol_paths(self, S0, r, q, times, n_paths, rng,
                                 return_variance):
        """xi = 0: v(t) follows the deterministic CIR mean; exact lognormal."""
        dts = np.diff(times)
        m = dts.size
        v = self.v0
        x = np.full(n_paths, math.log(S0))
        S_out = np.empty((n_paths, m + 1))
        S_out[:, 0] = S0
        if return_variance:
            v_out = np.empty((n_paths, m + 1)); v_out[:, 0] = v
        for k, dt in enumerate(dts):
            E = math.exp(-self.kappa * dt)
            # v(t) = theta + (v - theta) e^{-kappa t}; its exact integral over
            # the step is theta*dt + (v - theta)(1 - E)/kappa, with the
            # kappa -> 0 limit v*dt (v frozen) taken explicitly -- the naive
            # formula silently returns theta*dt at kappa == 0, which is wrong.
            if self.kappa > 1e-12:
                v_int = self.theta * dt + (v - self.theta) * (1.0 - E) / self.kappa
            else:
                v_int = v * dt
            Z = rng.standard_normal(n_paths)
            x = x + (r - q) * dt - 0.5 * v_int + np.sqrt(max(v_int, 0.0)) * Z
            v = self.theta + (v - self.theta) * E
            S_out[:, k + 1] = np.exp(x)
            if return_variance:
                v_out[:, k + 1] = v
        if return_variance:
            return S_out, v_out, {"qe_mc_fallback_steps": 0}
        return S_out


# --------------------------------------------------------------------------- #
# Merton jump-diffusion
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Merton:
    sigma: float
    lam: float
    mu_j: float
    sigma_j: float

    def __post_init__(self) -> None:
        if self.sigma < 0 or self.lam < 0 or self.sigma_j < 0:
            raise InputValidationError("sigma, lam, sigma_j must be >= 0")

    @property
    def kbar(self) -> float:
        return math.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0

    def sample_paths(
        self, S0: float, r: float, q: float, times: np.ndarray,
        n_paths: int, rng: np.random.Generator,
    ) -> np.ndarray:
        """Exact per-step sampling (Gaussian conditional on Poisson jumps)."""
        times = _validate_times(times)
        dts = np.diff(times)
        m = dts.size
        kbar = self.kbar
        logS = np.full(n_paths, math.log(S0))
        out = np.empty((n_paths, m + 1))
        out[:, 0] = S0
        for k, dt in enumerate(dts):
            Z1 = rng.standard_normal(n_paths)
            n_jumps = rng.poisson(self.lam * dt, size=n_paths)
            Z2 = rng.standard_normal(n_paths)
            jump = n_jumps * self.mu_j + np.sqrt(n_jumps) * self.sigma_j * Z2
            logS = (logS
                    + (r - q - 0.5 * self.sigma**2 - self.lam * kbar) * dt
                    + self.sigma * math.sqrt(dt) * Z1
                    + jump)
            out[:, k + 1] = np.exp(logS)
        return out
