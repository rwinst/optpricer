"""Part 1 validation: implied volatility solver."""
import math

import numpy as np
import pytest

from optpricer.analytic import bs_price, implied_vol, no_arbitrage_bounds
from optpricer.types import ArbitrageViolationError, InputValidationError


@pytest.mark.parametrize("ot", ["call", "put"])
@pytest.mark.parametrize("moneyness", [0.6, 0.85, 1.0, 1.15, 1.6])
@pytest.mark.parametrize("sigma", [0.08, 0.25, 0.7])
@pytest.mark.parametrize("T", [0.05, 0.5, 2.0])
def test_round_trip_grid(ot, moneyness, sigma, T):
    S, r, q = 100.0, 0.04, 0.015
    K = S * moneyness
    p = bs_price(S, K, T, r, q, sigma, ot)
    lower, _ = no_arbitrage_bounds(S, K, T, r, q, ot)
    if p - lower < 1e-12 * max(1.0, S):  # numerically at intrinsic: IV -> 0
        assert implied_vol(p, S, K, T, r, q, ot) == 0.0
        return
    iv = implied_vol(p, S, K, T, r, q, ot)
    assert iv == pytest.approx(sigma, abs=1e-7)


def test_deep_otm_tiny_vega_still_solves():
    # ~5 sigma OTM: price ~ 5e-7, vega ~ 2e-5 -- Newton from the
    # Brenner-Subrahmanyam seed is on a nearly flat shelf; the solver must
    # still land (via its Brent safeguard if Newton stalls). Correctness is
    # asserted in PRICE space, the meaningful metric where sigma -> price is
    # this flat.
    S, K, T, r, q, sigma = 100.0, 250.0, 0.25, 0.02, 0.0, 0.35
    p = bs_price(S, K, T, r, q, sigma, "call")
    assert 1e-8 < p < 1e-5  # genuinely deep, but above the intrinsic epsilon
    iv = implied_vol(p, S, K, T, r, q, "call")
    assert bs_price(S, K, T, r, q, iv, "call") == pytest.approx(p, rel=1e-6)
    assert iv == pytest.approx(sigma, abs=1e-4)


def test_violation_below_lower_bound_raises_loudly():
    S, K, T, r, q = 100.0, 80.0, 1.0, 0.05, 0.0
    lower, _ = no_arbitrage_bounds(S, K, T, r, q, "call")
    with pytest.raises(ArbitrageViolationError) as ei:
        implied_vol(lower - 0.01, S, K, T, r, q, "call")
    assert "no-arbitrage" in str(ei.value).lower()


def test_violation_above_upper_bound_raises_loudly():
    S, K, T, r, q = 100.0, 100.0, 1.0, 0.05, 0.02
    _, upper = no_arbitrage_bounds(S, K, T, r, q, "call")
    with pytest.raises(ArbitrageViolationError):
        implied_vol(upper + 0.01, S, K, T, r, q, "call")
    with pytest.raises(ArbitrageViolationError):
        implied_vol(upper * (1 - 1e-14), S, K, T, r, q, "call")  # at the bound


def test_price_at_intrinsic_lower_bound_returns_zero_vol():
    S, K, T, r, q = 120.0, 100.0, 1.0, 0.05, 0.0
    lower, _ = no_arbitrage_bounds(S, K, T, r, q, "call")
    assert lower > 0
    assert implied_vol(lower, S, K, T, r, q, "call") == 0.0


def test_bad_inputs_fail_fast():
    with pytest.raises(InputValidationError):
        implied_vol(5.0, 100.0, 100.0, 0.0, 0.05)  # T = 0
    with pytest.raises(InputValidationError):
        implied_vol(math.nan, 100.0, 100.0, 1.0, 0.05)
    with pytest.raises(InputValidationError):
        implied_vol(5.0, -100.0, 100.0, 1.0, 0.05)


def test_put_round_trip_with_dividends_short_expiry():
    S, K, T, r, q, sigma = 250.0, 180.0, 0.03, 0.01, 0.06, 0.45
    p = bs_price(S, K, T, r, q, sigma, "put")
    assert implied_vol(p, S, K, T, r, q, "put") == pytest.approx(sigma, abs=1e-6)


def test_many_random_round_trips():
    rng = np.random.default_rng(7)
    for _ in range(150):
        S = float(rng.uniform(10, 500))
        K = S * float(rng.uniform(0.5, 2.0))
        T = float(rng.uniform(0.02, 4.0))
        r = float(rng.uniform(-0.01, 0.10))
        q = float(rng.uniform(0.0, 0.06))
        sigma = float(rng.uniform(0.02, 1.2))
        ot = "call" if rng.random() < 0.5 else "put"
        p = bs_price(S, K, T, r, q, sigma, ot)
        lower, _ = no_arbitrage_bounds(S, K, T, r, q, ot)
        if p - lower < 1e-11 * max(1.0, S, K):
            continue  # indistinguishable from intrinsic in float64
        iv = implied_vol(p, S, K, T, r, q, ot)
        # round-trip through the PRICE map (the meaningful metric where the
        # sigma->price map is nearly flat)
        assert bs_price(S, K, T, r, q, iv, ot) == pytest.approx(
            p, abs=1e-8 * max(1.0, p)
        )
