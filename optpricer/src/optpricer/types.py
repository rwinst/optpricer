"""Core types: input dataclasses, result container, exceptions.

Design (Part 6):
    price(option: OptionSpec, market: MarketData, engine: PricingEngine) -> PriceResult

* All inputs are FROZEN dataclasses. Pricing inputs are values, not objects with
  identity; freezing them makes them hashable, safe to share across threads /
  joblib workers, and impossible to mutate mid-computation.
* Validation happens in __post_init__ -> fail fast with an informative
  exception, never a silent NaN downstream.
* PriceResult ALWAYS carries (price, std_error, ci). Deterministic engines set
  std_error = 0 and a degenerate CI. Monte Carlo engines must never return a
  bare float: a point estimate without an error bar is a lie about precision.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class OptPricerError(Exception):
    """Base class for all optpricer errors."""


class InputValidationError(OptPricerError, ValueError):
    """An input violates its domain (S <= 0, sigma <= 0, p outside (0,1), ...)."""


class ArbitrageViolationError(OptPricerError, ValueError):
    """A quoted price violates static no-arbitrage bounds.

    No implied volatility exists for such a price: the Black-Scholes map
    sigma -> price is a bijection from (0, inf) onto the OPEN interval
    (lower_bound, upper_bound). A quote outside the closed interval is an
    arbitrage, not a data point. We refuse loudly rather than return garbage.
    """


class ConvergenceError(OptPricerError, RuntimeError):
    """An iterative solver failed to converge within its budget."""


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"

    @property
    def sign(self) -> int:
        """+1 for calls, -1 for puts. payoff = max(sign*(S-K), 0)."""
        return 1 if self is OptionType.CALL else -1


class ExerciseStyle(str, Enum):
    EUROPEAN = "european"
    AMERICAN = "american"


# --------------------------------------------------------------------------- #
# Market data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MarketData:
    """Observable market state: spot, continuously-compounded flat rate r,
    continuous dividend yield q.

    Volatility is deliberately NOT here: sigma is a *model* parameter (GBM),
    not an observable. Heston has no single sigma at all. Models live in
    :mod:`optpricer.models` and are attached to engines.
    """

    spot: float
    rate: float
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        if not (self.spot > 0.0 and math.isfinite(self.spot)):
            raise InputValidationError(f"spot must be finite and > 0, got {self.spot}")
        if not math.isfinite(self.rate):
            raise InputValidationError(f"rate must be finite, got {self.rate}")
        if not math.isfinite(self.dividend_yield):
            raise InputValidationError(
                f"dividend_yield must be finite, got {self.dividend_yield}"
            )

    @property
    def df(self):  # noqa: ANN201 - convenience closures
        """Discount factor function t -> e^{-r t}."""
        r = self.rate
        return lambda t: math.exp(-r * t)


# --------------------------------------------------------------------------- #
# Option specification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class OptionSpec:
    """A contract: payoff + maturity + exercise style.

    ``payoff`` is any object from :mod:`optpricer.payoffs`. Engines compose
    process x payoff, so adding a new payoff requires zero engine changes
    (Part 5 orthogonality requirement).
    """

    payoff: Any  # payoffs.Payoff; Any avoids a circular import at type level
    maturity: float
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN

    def __post_init__(self) -> None:
        if not (self.maturity > 0.0 and math.isfinite(self.maturity)):
            raise InputValidationError(
                f"maturity must be finite and > 0, got {self.maturity}. "
                "(The analytic functions in optpricer.analytic handle the "
                "T -> 0 limit explicitly if you need an expiring option.)"
            )

    # Convenience accessors for vanilla-shaped payoffs -----------------------
    @property
    def strike(self) -> float:
        return self.payoff.strike

    @property
    def option_type(self) -> OptionType:
        return self.payoff.option_type


def vanilla(
    option_type: OptionType | str,
    strike: float,
    maturity: float,
    exercise: ExerciseStyle | str = ExerciseStyle.EUROPEAN,
) -> OptionSpec:
    """Convenience constructor for plain vanilla options."""
    from .payoffs import VanillaPayoff  # local import to avoid cycle

    try:
        ot = OptionType(option_type)
    except ValueError as e:
        raise InputValidationError(
            f"option_type must be one of {[m.value for m in OptionType]}, "
            f"got {option_type!r}"
        ) from e
    try:
        ex = ExerciseStyle(exercise)
    except ValueError as e:
        raise InputValidationError(
            f"exercise must be one of {[m.value for m in ExerciseStyle]}, "
            f"got {exercise!r}"
        ) from e
    return OptionSpec(
        payoff=VanillaPayoff(ot, float(strike)),
        maturity=float(maturity),
        exercise=ex,
    )


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class PriceResult:
    """Every engine returns this. Never a bare float.

    price      : point estimate
    std_error  : Monte Carlo standard error (0.0 for deterministic engines)
    ci         : (low, high) confidence interval at ``ci_level``
    greeks     : dict of sensitivities if the engine produces them, else {}
    diagnostics: engine-specific extras (timings, n_paths, convergence info,
                 exercise boundary, duality gap, ...)
    """

    price: float
    std_error: float
    ci: tuple[float, float]
    ci_level: float = 0.95
    greeks: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    engine: str = ""

    def __post_init__(self) -> None:
        bad = (
            not math.isfinite(self.price)
            or not math.isfinite(self.std_error)
            or not all(math.isfinite(c) for c in self.ci)
        )
        if bad:
            raise InputValidationError(
                "Engine produced a non-finite price/std_error/ci - this is a "
                "bug upstream; engines must raise informative exceptions "
                "instead of emitting NaN or inf."
            )

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        if self.std_error > 0:
            return (
                f"{self.price:.6f} +/- {self.std_error:.6f} "
                f"(95% CI [{self.ci[0]:.6f}, {self.ci[1]:.6f}], {self.engine})"
            )
        return f"{self.price:.6f} ({self.engine})"


# --------------------------------------------------------------------------- #
# Engine protocol + top-level entry point
# --------------------------------------------------------------------------- #
@runtime_checkable
class PricingEngine(Protocol):
    """Structural interface: anything with .price(option, market) is an engine."""

    def price(self, option: OptionSpec, market: MarketData) -> PriceResult: ...


def price(option: OptionSpec, market: MarketData, engine: PricingEngine) -> PriceResult:
    """Top-level entry point (Part 6 API shape). Engines are swappable at the
    call site; the option and market descriptions never change."""
    return engine.price(option, market)
