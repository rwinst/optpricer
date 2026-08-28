"""Part 7: property-based tests (hypothesis).

Example-based tests check points; these check LAWS on randomized inputs,
with hypothesis shrinking any counterexample to a minimal one. Budgets are
kept small (max_examples 15-30, deadline off) so the whole suite stays
fast on one core; the laws are cheap to evaluate but priceless to violate.
"""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from optpricer.analytic import bs_price, implied_vol, no_arbitrage_bounds
from optpricer.lattice import binomial_price
from optpricer.payoffs import VanillaPayoff
from optpricer.types import (
    InputValidationError,
    MarketData,
    OptionSpec,
    OptionType,
    PriceResult,
    vanilla,
)

spots = st.floats(20.0, 400.0)
strikes = st.floats(20.0, 400.0)
mats = st.floats(0.05, 3.0)
rates = st.floats(-0.02, 0.12)
divs = st.floats(0.0, 0.08)
vols = st.floats(0.05, 0.9)
types = st.sampled_from(["call", "put"])


@settings(max_examples=30, deadline=None)
@given(S=spots, K=strikes, T=mats, r=rates, q=divs, sig=vols, ot=types)
def test_price_respects_no_arbitrage_bounds(S, K, T, r, q, sig, ot):
    p = bs_price(S, K, T, r, q, sig, ot)
    lo, hi = no_arbitrage_bounds(S, K, T, r, q, ot)
    assert lo - 1e-9 <= p <= hi + 1e-9


@settings(max_examples=25, deadline=None)
@given(K=strikes, T=mats, r=rates, q=divs, sig=vols)
def test_call_monotone_increasing_in_spot(K, T, r, q, sig):
    S = np.linspace(30.0, 350.0, 9)
    p = bs_price(S, K, T, r, q, sig, "call")
    assert np.all(np.diff(p) >= -1e-10)


@settings(max_examples=25, deadline=None)
@given(S=spots, K=strikes, T=mats, r=rates, q=divs, ot=types)
def test_price_monotone_increasing_in_vol(S, K, T, r, q, ot):
    sig = np.linspace(0.05, 1.0, 8)
    p = bs_price(S, K, T, r, q, sig, ot)
    assert np.all(np.diff(p) >= -1e-10)


@settings(max_examples=20, deadline=None)
@given(S=spots, m=st.floats(0.7, 1.4), T=st.floats(0.1, 2.0),
       r=st.floats(0.0, 0.10), q=divs, sig=st.floats(0.1, 0.6), ot=types)
def test_implied_vol_round_trip(S, m, T, r, q, sig, ot):
    K = S * m
    p = bs_price(S, K, T, r, q, sig, ot)
    lo, _ = no_arbitrage_bounds(S, K, T, r, q, ot)
    if p - lo < 1e-10 * max(1.0, S):
        return  # indistinguishable from intrinsic; solver returns 0 by design
    iv = implied_vol(p, S, K, T, r, q, ot)
    assert bs_price(S, K, T, r, q, iv, ot) == pytest.approx(p, abs=1e-7 * max(1.0, p))


@settings(max_examples=15, deadline=None)
@given(S=st.floats(60.0, 160.0), K=st.floats(60.0, 160.0),
       T=st.floats(0.2, 2.0), r=st.floats(0.0, 0.10), q=st.floats(0.0, 0.06),
       sig=st.floats(0.1, 0.5), ot=types)
def test_american_worth_at_least_european(S, K, T, r, q, sig, ot):
    po = VanillaPayoff(OptionType(ot), K)
    eu = binomial_price(S, r, q, T, sig, po, 101, "lr", american=False)["price"]
    am = binomial_price(S, r, q, T, sig, po, 101, "lr", american=True)["price"]
    assert am >= eu - 1e-9
    assert am >= max((K - S) if ot == "put" else (S - K), 0.0) - 1e-9  # >= intrinsic


def test_frozen_dataclasses_validate_and_reject_mutation():
    with pytest.raises(InputValidationError):
        MarketData(spot=-5.0, rate=0.05)
    with pytest.raises(InputValidationError):
        MarketData(spot=100.0, rate=float("nan"))
    with pytest.raises(InputValidationError):
        vanilla("call", -10.0, 1.0)
    with pytest.raises(InputValidationError):
        vanilla("call", 100.0, 0.0)  # maturity must be > 0
    with pytest.raises(InputValidationError):
        vanilla("straddle", 100.0, 1.0)
    m = MarketData(spot=100.0, rate=0.05)
    with pytest.raises(Exception):  # frozen dataclass
        m.spot = 101.0


def test_price_result_rejects_nan_loudly():
    with pytest.raises(InputValidationError):
        PriceResult(price=float("nan"), std_error=0.0, ci=(0.0, 0.0))
    with pytest.raises(InputValidationError):
        PriceResult(price=1.0, std_error=float("inf"), ci=(1.0, 1.0))


def test_option_spec_passthrough():
    o = vanilla("put", 90.0, 0.5, "american")
    assert isinstance(o, OptionSpec)
    assert o.strike == 90.0
    assert o.option_type is OptionType.PUT
