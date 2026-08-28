"""Part 5 validation: exotics -- closed forms vs Monte Carlo.

The barrier test is the interesting one: the Reiner-Rubinstein formula
prices a CONTINUOUSLY monitored barrier, MC monitors DISCRETELY, and the
two disagree by design (a discrete monitor misses intra-interval
crossings, so a down-and-out is worth MORE discretely). The
Broadie-Glasserman-Kou correction H_eff = H * exp(-beta * sigma *
sqrt(T/m)) maps one to the other; the test verifies MC(discrete, m=250)
against the BGK-shifted closed form.
"""
import math

import numpy as np
import pytest

from optpricer.analytic import (
    barrier_price,
    bgk_adjusted_barrier,
    bs_price,
    geometric_asian_price,
)
from optpricer.mc.engine import MonteCarloEngine
from optpricer.models import GBM
from optpricer.payoffs import AsianPayoff, BarrierPayoff
from optpricer.types import MarketData, OptionType, vanilla

G = GBM(0.20)
MKT = MarketData(100.0, 0.05, 0.02)


def _opt(payoff, T=1.0):
    o = vanilla("call", payoff.strike, T)
    object.__setattr__(o, "payoff", payoff)
    return o


def test_geometric_asian_closed_form_vs_mc():
    for n_mon in (4, 12, 52):
        ref = geometric_asian_price(100, 100, 1.0, 0.05, 0.02, 0.20, n_mon, "call")
        res = MonteCarloEngine(G, n_paths=50_000, n_steps=n_mon, seed=n_mon).price(
            _opt(AsianPayoff(OptionType.CALL, 100.0, "geometric")), MKT)
        assert abs(res.price - ref) < 4 * res.std_error, n_mon


def test_geometric_below_arithmetic():
    # AM-GM: geometric mean <= arithmetic mean pathwise, so the call is cheaper
    geo = geometric_asian_price(100, 100, 1.0, 0.05, 0.02, 0.20, 12, "call")
    res = MonteCarloEngine(G, n_paths=50_000, n_steps=12, seed=2).price(
        _opt(AsianPayoff(OptionType.CALL, 100.0, "arithmetic")), MKT)
    assert geo < res.price + 4 * res.std_error


def test_barrier_formula_in_out_parity():
    for H in (70.0, 85.0, 95.0):
        do = barrier_price(100, 100, 1.0, 0.05, 0.02, 0.2, H, "down-and-out", "call")
        di = barrier_price(100, 100, 1.0, 0.05, 0.02, 0.2, H, "down-and-in", "call")
        van = bs_price(100, 100, 1.0, 0.05, 0.02, 0.2, "call")
        assert do + di == pytest.approx(van, rel=1e-10), H


def test_barrier_degenerate_cases():
    # barrier at/above spot: down-and-out is dead on arrival
    assert barrier_price(100, 100, 1.0, 0.05, 0.02, 0.2, 100.0,
                         "down-and-out", "call") == 0.0
    assert barrier_price(100, 100, 1.0, 0.05, 0.02, 0.2, 100.0,
                         "down-and-in", "call") == pytest.approx(
        bs_price(100, 100, 1.0, 0.05, 0.02, 0.2, "call"), rel=1e-12)
    # H -> 0: knock-out never triggers, price -> vanilla
    assert barrier_price(100, 100, 1.0, 0.05, 0.02, 0.2, 1e-8,
                         "down-and-out", "call") == pytest.approx(
        bs_price(100, 100, 1.0, 0.05, 0.02, 0.2, "call"), rel=1e-8)


def test_barrier_monotone_in_barrier_level():
    Hs = [70.0, 80.0, 90.0, 95.0]
    prices = [barrier_price(100, 100, 1.0, 0.05, 0.02, 0.2, H,
                            "down-and-out", "call") for H in Hs]
    assert all(a > b for a, b in zip(prices, prices[1:]))


def test_unsupported_formula_cases_point_to_mc():
    with pytest.raises(NotImplementedError):
        # barrier BETWEEN strike and spot (K < H < S): the H <= min(S, K)
        # Reiner-Rubinstein case doesn't cover it -> explicit pointer to MC
        barrier_price(100, 90, 1.0, 0.05, 0.02, 0.2, 95.0,
                      "down-and-out", "call")
    with pytest.raises(NotImplementedError):
        barrier_price(100, 100, 1.0, 0.05, 0.02, 0.2, 110.0,
                      "up-and-out", "call")


def test_bgk_correction_reconciles_discrete_mc_with_continuous_formula():
    """MC with m = 250 monitors vs the closed form evaluated at the
    BGK-shifted barrier. Without the shift the two differ by ~10 cents at
    this spacing; with it they agree inside MC noise."""
    H, m_mon, T = 85.0, 250, 1.0
    res = MonteCarloEngine(G, n_paths=120_000, n_steps=m_mon, seed=77).price(
        _opt(BarrierPayoff(OptionType.CALL, 100.0, H, "down-and-out"), T), MKT)
    H_eff = bgk_adjusted_barrier(H, 0.20, T, m_mon, "down")
    assert H_eff < H  # down barrier shifts DOWN (harder to hit discretely)
    ref_adj = barrier_price(100, 100, T, 0.05, 0.02, 0.2, H_eff,
                            "down-and-out", "call")
    ref_raw = barrier_price(100, 100, T, 0.05, 0.02, 0.2, H,
                            "down-and-out", "call")
    assert abs(res.price - ref_adj) < max(4 * res.std_error, 0.02)
    # and the correction genuinely mattered:
    assert abs(res.price - ref_raw) > abs(res.price - ref_adj)


def test_up_barrier_shifts_up():
    H_eff = bgk_adjusted_barrier(120.0, 0.2, 1.0, 50, "up")
    assert H_eff > 120.0
