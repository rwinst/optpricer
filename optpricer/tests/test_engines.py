"""Part 6 validation: the engine layer -- one option/market description,
swappable engines, uniform PriceResult contract."""
import math

import numpy as np
import pytest

from optpricer import (
    GBM,
    BlackScholesEngine,
    Heston,
    HestonAnalyticEngine,
    LatticeEngine,
    LongstaffSchwartzEngine,
    MarketData,
    Merton,
    MertonAnalyticEngine,
    MonteCarloEngine,
    price,
    vanilla,
)
from optpricer.analytic import black76_price, bs_price
from optpricer.types import InputValidationError

CALL = vanilla("call", 100.0, 1.0)
AM_PUT = vanilla("put", 100.0, 1.0, "american")
MKT = MarketData(spot=100.0, rate=0.05, dividend_yield=0.02)


def test_black_scholes_engine_contract():
    res = price(CALL, MKT, BlackScholesEngine(GBM(0.20)))
    assert res.price == pytest.approx(bs_price(100, 100, 1, 0.05, 0.02, 0.2, "call"))
    assert res.std_error == 0.0
    assert res.ci == (res.price, res.price)
    assert set(res.greeks) >= {"delta", "gamma", "vega", "theta", "rho",
                               "vanna", "volga", "charm", "speed"}
    assert res.engine == "BlackScholesEngine"
    assert res.diagnostics["time_sec"] >= 0


def test_black76_via_market_data_mapping():
    """Options on futures: q = r kills the carry, spot slot holds F."""
    F, r, T, sig = 19.0, 0.10, 0.75, 0.28
    res = price(vanilla("call", 19.0, T), MarketData(spot=F, rate=r,
                                                     dividend_yield=r),
                BlackScholesEngine(GBM(sig)))
    assert res.price == pytest.approx(black76_price(F, 19.0, T, r, sig, "call"),
                                      rel=1e-12)


def test_analytic_engines_reject_american_with_pointer():
    for eng in (BlackScholesEngine(GBM(0.2)),
                HestonAnalyticEngine(Heston(2, 0.04, 0.3, -0.7, 0.04)),
                MertonAnalyticEngine(Merton(0.2, 0.5, -0.1, 0.25))):
        with pytest.raises(InputValidationError):
            price(AM_PUT, MKT, eng)


def test_analytic_engines_reject_exotics_with_pointer():
    from optpricer.payoffs import AsianPayoff
    from optpricer.types import OptionType

    opt = vanilla("call", 100.0, 1.0)
    object.__setattr__(opt, "payoff", AsianPayoff(OptionType.CALL, 100.0,
                                                  "arithmetic"))
    with pytest.raises(InputValidationError, match="MonteCarloEngine"):
        price(opt, MKT, BlackScholesEngine(GBM(0.2)))


def test_heston_and_merton_engines_price():
    h = price(CALL, MarketData(100, 0.03, 0.0),
              HestonAnalyticEngine(Heston(2, 0.04, 0.3, -0.7, 0.04)))
    assert h.price == pytest.approx(9.2425, abs=2e-3)
    m = price(CALL, MarketData(100, 0.05, 0.0),
              MertonAnalyticEngine(Merton(0.2, 0.5, -0.1, 0.25)))
    assert m.price == pytest.approx(12.7355, abs=2e-3)
    assert m.diagnostics["tail_bound"] < 1e-8


def test_lattice_engine_richardson_and_boundary():
    res = price(CALL, MKT, LatticeEngine(GBM(0.2), "crr", 256, richardson=True))
    bs = bs_price(100, 100, 1, 0.05, 0.02, 0.2, "call")
    assert res.price == pytest.approx(bs, abs=5e-5)
    assert res.diagnostics["richardson"] is True
    assert {"V_N", "V_2N"} <= set(res.diagnostics)

    b = price(AM_PUT, MarketData(100, 0.10, 0.0),
              LatticeEngine(GBM(0.2), "crr", 300, return_boundary=True))
    tb, sb = b.diagnostics["exercise_boundary"]
    assert len(tb) == len(sb) > 50
    assert sb[-1] == pytest.approx(100.0)


def test_lattice_engine_trinomial_and_methods_label():
    res = price(CALL, MKT, LatticeEngine(GBM(0.2), "trinomial", 600))
    assert res.price == pytest.approx(
        bs_price(100, 100, 1, 0.05, 0.02, 0.2, "call"), abs=3e-3)
    assert "trinomial" in res.engine


def test_mc_engine_through_protocol():
    res = price(CALL, MKT, MonteCarloEngine(GBM(0.2), n_paths=20_000, seed=1))
    assert res.std_error > 0
    assert res.ci[0] < res.price < res.ci[1]
    assert res.ci_level == 0.95


def test_lsm_engine_ci_level_and_bias_label():
    res = price(AM_PUT, MarketData(100, 0.10, 0.0),
                LongstaffSchwartzEngine(GBM(0.2), n_paths=30_000, n_steps=20,
                                        seed=2, ci_level=0.99))
    assert res.ci_level == 0.99
    z99 = 2.5758293035489004
    assert res.ci[1] - res.price == pytest.approx(z99 * res.std_error, rel=1e-9)
    assert "low" in res.diagnostics["bias"]


def test_frozen_engines_are_reusable_and_hashable_config():
    eng = BlackScholesEngine(GBM(0.2))
    p1 = price(CALL, MKT, eng).price
    p2 = price(vanilla("put", 100.0, 1.0), MKT, eng).price
    assert p1 - p2 == pytest.approx(
        100 * math.exp(-0.02) - 100 * math.exp(-0.05), rel=1e-12)
