"""optpricer: option pricing -- analytic, lattice, Monte Carlo, American MC,
stochastic volatility and jumps.

    from optpricer import price, vanilla, MarketData
    from optpricer.engines import BlackScholesEngine
    from optpricer.models import GBM

    opt = vanilla("call", strike=100, maturity=1.0)
    mkt = MarketData(spot=100, rate=0.05, dividend_yield=0.02)
    result = price(opt, mkt, BlackScholesEngine(GBM(sigma=0.20)))
    result.price, result.greeks["delta"]
"""
from . import analytic, engines, models, payoffs
from .american import andersen_broadie_upper, lsm_price
from .engines import (
    BlackScholesEngine,
    HestonAnalyticEngine,
    LatticeEngine,
    LongstaffSchwartzEngine,
    MertonAnalyticEngine,
    MonteCarloEngine,
)
from .models import GBM, Heston, Merton
from .payoffs import AsianPayoff, BarrierPayoff, LookbackPayoff, VanillaPayoff
from .types import (
    ArbitrageViolationError,
    ConvergenceError,
    ExerciseStyle,
    InputValidationError,
    MarketData,
    OptionSpec,
    OptionType,
    OptPricerError,
    PriceResult,
    PricingEngine,
    price,
    vanilla,
)

__version__ = "1.0.0"
__all__ = [
    "price", "vanilla", "OptionSpec", "MarketData", "PriceResult",
    "OptionType", "ExerciseStyle", "PricingEngine",
    "OptPricerError", "InputValidationError", "ArbitrageViolationError",
    "ConvergenceError",
    "GBM", "Heston", "Merton",
    "VanillaPayoff", "AsianPayoff", "BarrierPayoff", "LookbackPayoff",
    "BlackScholesEngine", "HestonAnalyticEngine", "MertonAnalyticEngine",
    "LatticeEngine", "MonteCarloEngine", "LongstaffSchwartzEngine",
    "lsm_price", "andersen_broadie_upper",
    "analytic", "models", "payoffs", "engines",
]
