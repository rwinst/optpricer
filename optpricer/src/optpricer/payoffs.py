"""Payoffs (Part 5). The other half of the process x payoff orthogonality.

Contract: a payoff object exposes

    value(paths, times) -> (n_paths,) ndarray
        Undiscounted payoff paid at maturity T = times[-1], computed from a
        full path array of shape (n_paths, len(times)) with times[0] == 0
        and paths[:, 0] == S0. Path-dependent payoffs read whatever columns
        they need; vanillas read only the last one.

    path_dependent : bool
        False -> engines may simulate a single step straight to T (exact for
        GBM/Merton), a large saving.

    intrinsic(S) -> ndarray            [early-exercisable payoffs only]
        Immediate-exercise value at spot S. Lattice and LSM engines require
        it; it is what makes "American" meaningful for the contract.

Adding a new payoff = writing one small class here. No engine changes --
this is asserted by the test suite pricing every payoff through the same
MonteCarloEngine untouched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .types import InputValidationError, OptionType

__all__ = [
    "VanillaPayoff",
    "AsianPayoff",
    "BarrierPayoff",
    "LookbackPayoff",
]


def _sign(ot: OptionType) -> float:
    return 1.0 if ot is OptionType.CALL else -1.0


# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class VanillaPayoff:
    """max(sign * (S_T - K), 0)."""

    option_type: OptionType
    strike: float
    path_dependent: bool = False

    def __post_init__(self) -> None:
        if not (self.strike > 0 and math.isfinite(self.strike)):
            raise InputValidationError(f"strike must be > 0, got {self.strike}")
        object.__setattr__(self, "option_type", OptionType(self.option_type))

    def intrinsic(self, S: np.ndarray) -> np.ndarray:
        return np.maximum(_sign(self.option_type) * (np.asarray(S) - self.strike), 0.0)

    def value(self, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        return self.intrinsic(paths[:, -1])


# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class AsianPayoff:
    """Fixed-strike Asian on the discrete average of S over times[1:].

    averaging: 'arithmetic' (no closed form; the MC target) or 'geometric'
    (exact lognormal closed form in optpricer.analytic.exotics -- which is
    precisely why the geometric contract on the SAME monitoring grid is the
    canonical control variate for the arithmetic one).

    The averaging grid is times[1:] -- t0 is excluded because S0 is
    deterministic and including it only shifts/shrinks the average by a
    known constant. The closed form in exotics.geometric_asian_price uses
    the same convention; grids must match for the control variate to be
    unbiased.
    """

    option_type: OptionType
    strike: float
    averaging: str = "arithmetic"
    path_dependent: bool = True

    def __post_init__(self) -> None:
        if not (self.strike > 0 and math.isfinite(self.strike)):
            raise InputValidationError(f"strike must be > 0, got {self.strike}")
        if self.averaging not in ("arithmetic", "geometric"):
            raise InputValidationError(
                f"averaging must be 'arithmetic' or 'geometric', got {self.averaging!r}"
            )
        object.__setattr__(self, "option_type", OptionType(self.option_type))

    def value(self, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        obs = paths[:, 1:]
        if self.averaging == "arithmetic":
            avg = obs.mean(axis=1)
        else:
            avg = np.exp(np.log(obs).mean(axis=1))
        return np.maximum(_sign(self.option_type) * (avg - self.strike), 0.0)


# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class BarrierPayoff:
    """Discretely monitored knock-in / knock-out vanilla.

    barrier_type: 'down-and-out', 'down-and-in', 'up-and-out', 'up-and-in'.

    Monitoring: EVERY point of the simulated path including t0 (a spot
    already through the barrier at inception is treated as already
    triggered). The number of *random* monitoring dates is len(times) - 1;
    that is the ``m`` to feed Broadie-Glasserman-Kou when comparing against
    a continuous-barrier closed form:

        H_eff = H exp(-beta sigma sqrt(T/m))  for down barriers (BGK beta =
        0.5826): the discrete monitor misses excursions between dates, so the
        discretely-monitored knock-out is worth MORE than the continuous one;
        the continuous formula evaluated at the shifted barrier reproduces
        the discrete price to o(m^{-1/2}). Equidistant grids only.

    In-out parity holds PATHWISE by construction: for the same path,
    knocked-in payoff + knocked-out payoff == vanilla payoff. The test suite
    asserts this exactly (not just in expectation).
    """

    option_type: OptionType
    strike: float
    barrier: float
    barrier_type: str
    path_dependent: bool = True

    def __post_init__(self) -> None:
        if not (self.strike > 0 and self.barrier > 0):
            raise InputValidationError("strike and barrier must be > 0")
        bt = self.barrier_type.lower().replace("_", "-")
        if bt not in ("down-and-out", "down-and-in", "up-and-out", "up-and-in"):
            raise InputValidationError(f"unknown barrier_type {self.barrier_type!r}")
        object.__setattr__(self, "barrier_type", bt)
        object.__setattr__(self, "option_type", OptionType(self.option_type))

    def value(self, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        vanilla = np.maximum(
            _sign(self.option_type) * (paths[:, -1] - self.strike), 0.0
        )
        if self.barrier_type.startswith("down"):
            hit = (paths <= self.barrier).any(axis=1)
        else:
            hit = (paths >= self.barrier).any(axis=1)
        knocked_out_alive = ~hit
        if self.barrier_type.endswith("out"):
            return np.where(knocked_out_alive, vanilla, 0.0)
        return np.where(hit, vanilla, 0.0)


# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class LookbackPayoff:
    """Discretely monitored lookback.

    strike is None  -> FLOATING strike:
        call: S_T - min_t S_t     (buy at the observed low)
        put :  max_t S_t - S_T    (sell at the observed high)
    strike is float -> FIXED strike:
        call: max(max_t S_t - K, 0)
        put : max(K - min_t S_t, 0)

    Extremes are taken over the whole simulated grid including t0. Fixed-
    strike lookbacks dominate the vanilla with the same (K, T) pathwise:
    max_t S_t >= S_T implies (max - K)^+ >= (S_T - K)^+ -- asserted per path
    in the tests.
    """

    option_type: OptionType
    strike: float | None = None
    path_dependent: bool = True

    def __post_init__(self) -> None:
        if self.strike is not None and not (self.strike > 0):
            raise InputValidationError("fixed strike must be > 0 (or None)")
        object.__setattr__(self, "option_type", OptionType(self.option_type))

    def value(self, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        if self.option_type is OptionType.CALL:
            if self.strike is None:
                return paths[:, -1] - paths.min(axis=1)
            return np.maximum(paths.max(axis=1) - self.strike, 0.0)
        if self.strike is None:
            return paths.max(axis=1) - paths[:, -1]
        return np.maximum(self.strike - paths.min(axis=1), 0.0)
