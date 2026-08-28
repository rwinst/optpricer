"""Part 3/5 validation: the Monte Carlo engine and variance reduction.

Statistical tests use fixed seeds and 4-sigma tolerances: a correct
implementation fails a 4-sigma check with probability ~6e-5 per run, and
seeds are pinned so a pass today is a pass tomorrow. The CI COVERAGE test
is the one that actually validates the error bars themselves: 100
independent runs, count how many nominal-95% intervals contain the known
BS price. Binomial(100, 0.95) puts [88, 100] at ~0.999 probability, so a
count outside that band means the std errors are wrong, not unlucky.
"""
import math

import numpy as np
import pytest

from optpricer.analytic import bs_price, geometric_asian_price
from optpricer.mc.engine import MonteCarloEngine
from optpricer.models import GBM, Heston, Merton, make_rng
from optpricer.payoffs import AsianPayoff, BarrierPayoff, LookbackPayoff, VanillaPayoff
from optpricer.types import InputValidationError, MarketData, OptionType, vanilla

MKT = MarketData(spot=100.0, rate=0.05, dividend_yield=0.02)
CALL = vanilla("call", 100.0, 1.0)
BS_REF = bs_price(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, "call")
G = GBM(0.20)


def test_plain_mc_within_4_se_and_se_sane():
    res = MonteCarloEngine(G, n_paths=80_000, seed=11).price(CALL, MKT)
    assert abs(res.price - BS_REF) < 4 * res.std_error
    assert 0 < res.std_error < 0.1
    lo, hi = res.ci
    assert lo < res.price < hi


def test_ci_coverage_is_statistically_correct():
    """100 seeds x 4000 paths: count of 95% CIs covering truth must land in
    [88, 100], and the empirical std of the estimates must match the mean
    reported SE (ratio in [0.8, 1.25]) -- validating the error bars, not
    just the point estimate."""
    prices, ses, cover = [], [], 0
    for seed in range(100):
        r = MonteCarloEngine(G, n_paths=4_000, seed=seed).price(CALL, MKT)
        prices.append(r.price)
        ses.append(r.std_error)
        if r.ci[0] <= BS_REF <= r.ci[1]:
            cover += 1
    assert 88 <= cover <= 100, f"coverage {cover}/100 for nominal 95%"
    ratio = np.std(prices, ddof=1) / np.mean(ses)
    assert 0.8 < ratio < 1.25, f"empirical/reported SE ratio {ratio:.3f}"


def test_antithetic_helps_monotone_payoff():
    kw = dict(n_paths=40_000, seed=3)
    se_plain = MonteCarloEngine(G, **kw).price(CALL, MKT).std_error
    se_anti = MonteCarloEngine(G, antithetic=True, **kw).price(CALL, MKT).std_error
    assert se_anti < 0.8 * se_plain


def test_antithetic_useless_for_symmetric_payoff():
    """|S_T - F| is (nearly) even in Z: the antithetic pair average barely
    moves, so per-path variance reduction ~ vanishes. This is the
    documented failure mode: antithetic pays off only for payoffs with a
    strong odd-in-Z component."""

    class SymmetricPayoff:
        strike = 100.0  # unused; keeps duck-type happy

        def value(self, paths, times):  # engine applies discounting itself
            F = 100.0 * math.exp((0.05 - 0.02) * times[-1])
            return np.abs(paths[:, -1] - F)

    opt_like = vanilla("call", 100.0, 1.0)
    object.__setattr__(opt_like, "payoff", SymmetricPayoff())
    kw = dict(n_paths=40_000, seed=3)
    se_plain = MonteCarloEngine(G, **kw).price(opt_like, MKT).std_error
    se_anti = MonteCarloEngine(G, antithetic=True, **kw).price(opt_like, MKT).std_error
    assert se_anti > 0.8 * se_plain  # no meaningful gain


def test_terminal_stock_control_variate():
    kw = dict(n_paths=40_000, seed=5)
    plain = MonteCarloEngine(G, **kw).price(CALL, MKT)
    cv = MonteCarloEngine(G, control_variate="terminal_stock", **kw).price(CALL, MKT)
    assert cv.std_error < plain.std_error / 2
    assert abs(cv.price - BS_REF) < 4 * cv.std_error
    assert cv.diagnostics["cv_variance_reduction_factor"] > 4


def test_european_control_variate_on_asian():
    opt = vanilla("call", 100.0, 1.0)
    object.__setattr__(opt, "payoff", AsianPayoff(OptionType.CALL, 100.0, "arithmetic"))
    kw = dict(n_paths=30_000, n_steps=16, seed=9)
    plain = MonteCarloEngine(G, **kw).price(opt, MKT)
    cv = MonteCarloEngine(G, control_variate="geometric_asian", **kw).price(opt, MKT)
    assert cv.diagnostics["cv_variance_reduction_factor"] > 5
    assert abs(cv.price - plain.price) < 4 * (plain.std_error + cv.std_error)


def test_importance_sampling_rescues_deep_otm():
    deep = vanilla("call", 200.0, 0.25)
    truth = bs_price(100.0, 200.0, 0.25, 0.05, 0.02, 0.20, "call")
    kw = dict(n_paths=50_000, seed=13)
    plain = MonteCarloEngine(G, **kw).price(deep, MKT)
    tilted = MonteCarloEngine(G, importance_sampling=True, **kw).price(deep, MKT)
    # plain MC sees essentially no hits at ~10-sigma moneyness
    assert plain.price == 0.0 or plain.std_error / max(truth, 1e-300) > 1.0
    assert tilted.std_error < 0.2 * truth
    assert abs(tilted.price - truth) < 4 * tilted.std_error


def test_is_composes_with_antithetic():
    deep = vanilla("call", 150.0, 0.5)
    truth = bs_price(100.0, 150.0, 0.5, 0.05, 0.02, 0.20, "call")
    res = MonteCarloEngine(G, importance_sampling=True, antithetic=True,
                           n_paths=40_000, seed=21).price(deep, MKT)
    assert abs(res.price - truth) < 4 * res.std_error


def test_qmc_beats_pseudo_and_bridge_beats_no_bridge():
    kw = dict(n_paths=2**12, seed=17)
    se_ps = MonteCarloEngine(G, **kw).price(CALL, MKT).std_error
    se_q = MonteCarloEngine(G, qmc=True, qmc_replicates=16, **kw).price(CALL, MKT).std_error
    assert se_q < se_ps / 3
    # 64-dim Asian: bridge concentrates variance in early coordinates
    asian = vanilla("call", 100.0, 1.0)
    object.__setattr__(asian, "payoff", AsianPayoff(OptionType.CALL, 100.0, "arithmetic"))
    kw64 = dict(n_paths=2**11, n_steps=64, qmc=True, qmc_replicates=12, seed=19)
    se_bb = MonteCarloEngine(G, brownian_bridge=True, **kw64).price(asian, MKT).std_error
    se_nb = MonteCarloEngine(G, brownian_bridge=False, **kw64).price(asian, MKT).std_error
    assert se_bb < se_nb


def test_qmc_composition_guards():
    with pytest.raises(InputValidationError):
        MonteCarloEngine(G, qmc=True, antithetic=True, n_paths=1024).price(CALL, MKT)
    with pytest.raises(InputValidationError):
        MonteCarloEngine(G, qmc=True, importance_sampling=True,
                         n_paths=1024).price(CALL, MKT)
    with pytest.raises(InputValidationError):
        MonteCarloEngine(Heston(2, 0.04, 0.3, -0.7, 0.04), qmc=True,
                         n_paths=1024).price(CALL, MKT)
    with pytest.raises(InputValidationError):
        MonteCarloEngine(Heston(2, 0.04, 0.3, -0.7, 0.04),
                         antithetic=True, n_paths=1024).price(CALL, MKT)
    with pytest.raises(InputValidationError):  # American must go to LSM
        MonteCarloEngine(G, n_paths=1024).price(
            vanilla("put", 100.0, 1.0, "american"), MKT)


def test_seed_reproducibility_and_parallel_determinism():
    a = MonteCarloEngine(G, n_paths=20_000, seed=42).price(CALL, MKT)
    b = MonteCarloEngine(G, n_paths=20_000, seed=42).price(CALL, MKT)
    c = MonteCarloEngine(G, n_paths=20_000, seed=43).price(CALL, MKT)
    assert a.price == b.price and a.std_error == b.std_error
    assert a.price != c.price
    d1 = MonteCarloEngine(G, n_paths=20_000, seed=42, n_jobs=2).price(CALL, MKT)
    d2 = MonteCarloEngine(G, n_paths=20_000, seed=42, n_jobs=2).price(CALL, MKT)
    assert d1.price == d2.price


def test_heston_qe_matches_characteristic_function():
    from optpricer.analytic import heston_price

    h = Heston(kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.04)
    mkt = MarketData(100.0, 0.03, 0.0)
    ref = heston_price(100, 100, 1.0, 0.03, 0.0, 2.0, 0.04, 0.3, -0.7, 0.04, "call")
    res = MonteCarloEngine(h, n_paths=60_000, n_steps=32, seed=23).price(CALL, mkt)
    assert abs(res.price - ref) < max(4 * res.std_error, 0.04)


def test_merton_mc_matches_series():
    from optpricer.analytic import merton_price

    m = Merton(sigma=0.2, lam=0.5, mu_j=-0.1, sigma_j=0.25)
    mkt = MarketData(100.0, 0.05, 0.0)
    ref, _ = merton_price(100, 100, 1.0, 0.05, 0.0, 0.2, 0.5, -0.1, 0.25, "call")
    res = MonteCarloEngine(m, n_paths=120_000, n_steps=4, seed=29).price(CALL, mkt)
    assert abs(res.price - ref) < 4 * res.std_error


def test_barrier_in_out_parity_holds_pathwise():
    times = np.linspace(0, 1.0, 65)
    paths = G.sample_paths(100, 0.05, 0.02, times, 20_000, make_rng(31))
    van = VanillaPayoff(OptionType.CALL, 100.0)
    do = BarrierPayoff(OptionType.CALL, 100.0, 85.0, "down-and-out")
    di = BarrierPayoff(OptionType.CALL, 100.0, 85.0, "down-and-in")
    v = van.value(paths, times)
    total = do.value(paths, times) + di.value(paths, times)
    np.testing.assert_allclose(total, v, rtol=0, atol=1e-12)


def test_lookback_dominates_vanilla_pathwise():
    times = np.linspace(0, 1.0, 33)
    paths = G.sample_paths(100, 0.05, 0.02, times, 10_000, make_rng(37))
    lb = LookbackPayoff(OptionType.CALL, strike=100.0)  # fixed strike
    van = VanillaPayoff(OptionType.CALL, 100.0)
    assert np.all(lb.value(paths, times) >= van.value(paths, times) - 1e-12)


def test_geometric_asian_mc_matches_closed_form():
    n_mon = 12
    opt = vanilla("call", 100.0, 1.0)
    object.__setattr__(opt, "payoff", AsianPayoff(OptionType.CALL, 100.0, "geometric"))
    ref = geometric_asian_price(100, 100, 1.0, 0.05, 0.02, 0.20, n_mon, "call")
    res = MonteCarloEngine(G, n_paths=60_000, n_steps=n_mon, seed=41).price(opt, MKT)
    assert abs(res.price - ref) < 4 * res.std_error


def test_up_barrier_parity_and_floating_lookback_branches():
    times = np.linspace(0, 1.0, 33)
    paths = G.sample_paths(100, 0.05, 0.02, times, 10_000, make_rng(53))
    van = VanillaPayoff(OptionType.PUT, 100.0)
    uo = BarrierPayoff(OptionType.PUT, 100.0, 120.0, "up-and-out")
    ui = BarrierPayoff(OptionType.PUT, 100.0, 120.0, "up-and-in")
    np.testing.assert_allclose(
        uo.value(paths, times) + ui.value(paths, times),
        van.value(paths, times), atol=1e-12)
    # floating lookbacks are nonnegative BY CONSTRUCTION (buy the low /
    # sell the high can't lose against the terminal print)
    fl_c = LookbackPayoff(OptionType.CALL, strike=None)
    fl_p = LookbackPayoff(OptionType.PUT, strike=None)
    assert np.all(fl_c.value(paths, times) >= -1e-12)
    assert np.all(fl_p.value(paths, times) >= -1e-12)
    # and pathwise identities: S_T - min <= max - min, etc.
    assert np.all(fl_c.value(paths, times) <= paths.max(axis=1) - paths.min(axis=1) + 1e-12)


def test_european_cv_guard_needs_vanilla_and_gbm():
    with pytest.raises(InputValidationError):
        MonteCarloEngine(Merton(0.2, 0.5, -0.1, 0.25),
                         control_variate="european",
                         n_paths=1024).price(CALL, MarketData(100, 0.05, 0.0))


def test_is_with_explicit_drift_float():
    deep = vanilla("call", 200.0, 0.25)
    truth = bs_price(100.0, 200.0, 0.25, 0.05, 0.02, 0.20, "call")
    c = (math.log(200.0 / 100.0) - (0.05 - 0.02 - 0.02) * 0.25) / (0.2 * 0.5)
    res = MonteCarloEngine(G, importance_sampling=c, n_paths=50_000,
                           seed=61).price(deep, MKT)
    assert abs(res.price - truth) < 4 * res.std_error
