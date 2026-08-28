"""Engines (Part 6): swappable objects implementing the PricingEngine
protocol -- price(option, market) -> PriceResult. The option and market
descriptions never change; only the engine does.

    result = price(option, market, BlackScholesEngine(GBM(0.2)))
    result = price(option, market, LatticeEngine(GBM(0.2), "lr", steps=801))
    result = price(option, market, MonteCarloEngine(GBM(0.2), qmc=True))
    result = price(option, market, LongstaffSchwartzEngine(GBM(0.2), dual=True))

Black-76 note: an option on a futures price F is BSM with the carry forced
to zero (q = r). Engine-level usage: MarketData(spot=F, rate=r,
dividend_yield=r) with any engine here; the dedicated black76_price /
black76_greeks functions in optpricer.analytic wrap exactly that (with the
rho channel corrected to -T * price, see their docstring).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .american import andersen_broadie_upper, lsm_price
from .analytic.black_scholes import bs_greeks, bs_price
from .analytic.semianalytic import heston_price, merton_price
from .lattice import binomial_price, richardson, trinomial_price
from .models import GBM, Heston, Merton
from .mc.engine import MonteCarloEngine  # re-exported for a one-stop module
from .payoffs import VanillaPayoff
from .types import (
    ExerciseStyle,
    InputValidationError,
    MarketData,
    OptionSpec,
    PriceResult,
)

__all__ = [
    "BlackScholesEngine",
    "HestonAnalyticEngine",
    "MertonAnalyticEngine",
    "LatticeEngine",
    "MonteCarloEngine",
    "LongstaffSchwartzEngine",
]


def _need_vanilla(option: OptionSpec, engine_name: str) -> VanillaPayoff:
    if not isinstance(option.payoff, VanillaPayoff):
        raise InputValidationError(
            f"{engine_name} handles VanillaPayoff contracts; got "
            f"{type(option.payoff).__name__}. Exotic payoffs price through "
            "MonteCarloEngine (closed forms for the geometric Asian and the "
            "supported barrier cases are available as functions in "
            "optpricer.analytic)."
        )
    return option.payoff


def _need_european(option: OptionSpec, engine_name: str, hint: str) -> None:
    if option.exercise is not ExerciseStyle.EUROPEAN:
        raise InputValidationError(
            f"{engine_name} prices EUROPEAN exercise only; {hint}"
        )


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BlackScholesEngine:
    """Closed-form BSM for European vanillas, with the full Greek set."""

    model: GBM
    name: str = field(default="BlackScholesEngine", repr=False)

    def price(self, option: OptionSpec, market: MarketData) -> PriceResult:
        t0 = time.perf_counter()
        po = _need_vanilla(option, self.name)
        _need_european(option, self.name,
                       "use LatticeEngine or LongstaffSchwartzEngine for American.")
        S, r, q = market.spot, market.rate, market.dividend_yield
        K, T, sig = po.strike, option.maturity, self.model.sigma
        p = float(bs_price(S, K, T, r, q, sig, po.option_type))
        greeks = bs_greeks(S, K, T, r, q, sig, po.option_type)
        return PriceResult(
            price=p, std_error=0.0, ci=(p, p), greeks=greeks,
            diagnostics={"time_sec": time.perf_counter() - t0, "sigma": sig},
            engine=self.name,
        )


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HestonAnalyticEngine:
    """Semi-analytical Heston (characteristic function, little-trap form)."""

    model: Heston
    name: str = field(default="HestonAnalyticEngine", repr=False)

    def price(self, option: OptionSpec, market: MarketData) -> PriceResult:
        t0 = time.perf_counter()
        po = _need_vanilla(option, self.name)
        _need_european(option, self.name,
                       "American under Heston needs simulation-based methods.")
        m = self.model
        p = heston_price(market.spot, po.strike, option.maturity, market.rate,
                         market.dividend_yield, m.kappa, m.theta, m.xi, m.rho,
                         m.v0, po.option_type)
        return PriceResult(
            price=p, std_error=0.0, ci=(p, p),
            diagnostics={"time_sec": time.perf_counter() - t0,
                         "feller_satisfied": m.feller_satisfied,
                         "method": "Gil-Pelaez P1/P2, little-trap CF"},
            engine=self.name,
        )


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MertonAnalyticEngine:
    """Merton jump-diffusion Poisson-weighted BS series (documented
    truncation; the rigorous tail bound rides in diagnostics)."""

    model: Merton
    name: str = field(default="MertonAnalyticEngine", repr=False)

    def price(self, option: OptionSpec, market: MarketData) -> PriceResult:
        t0 = time.perf_counter()
        po = _need_vanilla(option, self.name)
        _need_european(option, self.name,
                       "American under Merton needs simulation-based methods.")
        m = self.model
        p, diag = merton_price(market.spot, po.strike, option.maturity,
                               market.rate, market.dividend_yield,
                               m.sigma, m.lam, m.mu_j, m.sigma_j,
                               po.option_type)
        diag["time_sec"] = time.perf_counter() - t0
        return PriceResult(price=p, std_error=0.0, ci=(p, p),
                           diagnostics=diag, engine=self.name)


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LatticeEngine:
    """CRR / Leisen-Reimer / Boyle-trinomial trees, European or American.

    richardson=True prices at (steps, 2*steps) and returns
    2 V(2N) - V(N); Greeks and (if requested) the exercise boundary come
    from the finer 2N tree. The boundary lands in
    diagnostics['exercise_boundary'] as (times, S_star) arrays.
    """

    model: GBM
    method: str = "crr"
    steps: int = 500
    richardson: bool = False
    return_boundary: bool = False
    name: str = field(default="LatticeEngine", repr=False)

    def price(self, option: OptionSpec, market: MarketData) -> PriceResult:
        t0 = time.perf_counter()
        po = _need_vanilla(option, self.name)
        american = option.exercise is ExerciseStyle.AMERICAN
        S, r, q = market.spot, market.rate, market.dividend_yield
        T, sig = option.maturity, self.model.sigma
        want_b = self.return_boundary and american

        def run(n: int, boundary: bool) -> dict:
            if self.method == "trinomial":
                return trinomial_price(S, r, q, T, sig, po, n, american,
                                       return_boundary=boundary)
            return binomial_price(S, r, q, T, sig, po, n, self.method,
                                  american, return_boundary=boundary)

        if self.richardson:
            coarse = run(self.steps, False)
            fine = run(2 * self.steps, want_b)
            p = 2.0 * fine["price"] - coarse["price"]
            base = fine
            diag_extra = {"richardson": True,
                          "V_N": coarse["price"], "V_2N": fine["price"]}
        else:
            base = run(self.steps, want_b)
            p = base["price"]
            diag_extra = {"richardson": False}

        diagnostics = {**base["diagnostics"], **diag_extra,
                       "american": american,
                       "time_sec": time.perf_counter() - t0}
        if want_b and base.get("boundary") is not None:
            diagnostics["exercise_boundary"] = base["boundary"]
        return PriceResult(price=float(p), std_error=0.0, ci=(float(p), float(p)),
                           greeks=base["greeks"], diagnostics=diagnostics,
                           engine=f"{self.name}[{self.method}]")


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LongstaffSchwartzEngine:
    """American Monte Carlo: LSM lower bound, optionally the Andersen-Broadie
    dual upper bound.

    PriceResult.price is the LSM LOWER bound (systematically low: it prices
    a specific suboptimal exercise policy -- diagnostics['bias'] says so in
    the result itself, per the Part 4 requirement). With dual=True,
    diagnostics also carry 'upper_bound', 'upper_std_error' and
    'duality_gap'; a wide gap is a diagnostic that the regression basis is
    too weak. The true price satisfies
        lower - k*SE_lo <= V <= upper + k*SE_up
    at the usual confidence levels; the benchmark validates this bracket
    against the tree-converged value.
    """

    model: GBM
    n_paths: int = 200_000
    n_steps: int = 50
    order: int = 3
    basis: str = "laguerre"
    two_pass: bool = True
    seed: int | None = None
    use_numba: bool = False
    dual: bool = False
    n_outer: int = 600
    n_inner: int = 256
    dual_method: str = "subsim"
    ci_level: float = 0.95
    name: str = field(default="LongstaffSchwartzEngine", repr=False)

    def price(self, option: OptionSpec, market: MarketData) -> PriceResult:
        t0 = time.perf_counter()
        po = _need_vanilla(option, self.name)
        if option.exercise is not ExerciseStyle.AMERICAN:
            raise InputValidationError(
                "LongstaffSchwartzEngine prices AMERICAN exercise; a European "
                "option needs no policy -- use MonteCarloEngine or "
                "BlackScholesEngine."
            )
        S, r, q = market.spot, market.rate, market.dividend_yield
        ss = np.random.SeedSequence(self.seed).spawn(2)
        res = lsm_price(self.model, S, r, q, option.maturity, po,
                        n_steps=self.n_steps, n_paths=self.n_paths,
                        order=self.order, basis=self.basis,
                        seed=ss[0], two_pass=self.two_pass,
                        use_numba=self.use_numba)
        diagnostics = dict(res["diagnostics"])
        if self.dual:
            up, up_se, dd = andersen_broadie_upper(
                self.model, S, r, q, po, res["coeffs"], res["times"],
                order=self.order, basis=self.basis,
                n_outer=self.n_outer, n_inner=self.n_inner, seed=ss[1],
                method=self.dual_method,
                value_coeffs=res.get("value_coeffs"),
            )
            diagnostics.update(
                upper_bound=up, upper_std_error=up_se,
                duality_gap=up - res["price"], dual=dd,
            )
        from scipy.special import ndtri

        z = float(ndtri(0.5 + self.ci_level / 2.0))
        se = res["std_error"]
        diagnostics["time_sec"] = time.perf_counter() - t0
        return PriceResult(
            price=res["price"], std_error=se,
            ci=(res["price"] - z * se, res["price"] + z * se),
            ci_level=self.ci_level, diagnostics=diagnostics, engine=self.name,
        )
