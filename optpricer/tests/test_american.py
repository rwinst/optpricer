"""Part 4 validation: LSM lower bound + Andersen-Broadie dual upper bound.

The headline check is the BRACKET on the standard benchmark American put
(S = K = 100, r = 10%, q = 0, sigma = 20%, T = 1):

    LSM - 3 SE  <=  converged tree value  <=  AB upper + 3 SE

using MODEST budgets so the whole suite stays fast; the convergence study
runs the large-budget version. Note the tree value is for the CONTINUOUS
American while LSM/AB price the 25-date Bermudan, which is worth slightly
less -- so the lower-side inequality is conservative by construction and
the upper side is the informative one.
"""
import numpy as np
import pytest

from optpricer.american import andersen_broadie_upper, design_matrix, lsm_price
from optpricer.analytic import bs_price
from optpricer.engines import LongstaffSchwartzEngine, MonteCarloEngine
from optpricer.lattice import binomial_price
from optpricer.models import GBM, Heston
from optpricer.payoffs import VanillaPayoff
from optpricer.types import InputValidationError, MarketData, OptionType, vanilla

PUT = VanillaPayoff(OptionType.PUT, 100.0)
G = GBM(0.20)
TREE = binomial_price(100, 0.10, 0.0, 1.0, 0.20, PUT, 2001, "lr",
                      american=True)["price"]


@pytest.fixture(scope="module")
def lsm():
    return lsm_price(G, 100, 0.10, 0.0, 1.0, PUT, n_steps=25, n_paths=60_000,
                     order=3, seed=42)


def test_benchmark_bracket_contains_tree(lsm):
    up, up_se, _ = andersen_broadie_upper(
        G, 100, 0.10, 0.0, PUT, lsm["coeffs"], lsm["times"],
        order=3, n_outer=300, n_inner=128, seed=7)
    lo = lsm["price"] - 3 * lsm["std_error"]
    hi = up + 3 * up_se
    assert lo <= TREE <= hi, f"bracket [{lo:.4f}, {hi:.4f}] misses tree {TREE:.4f}"
    assert up >= lsm["price"]  # a crossed bracket means a bug, full stop


def test_lsm_is_a_lower_bound(lsm):
    assert lsm["price"] <= TREE + 3 * lsm["std_error"]
    assert "low" in lsm["diagnostics"]["bias"]


def test_lsm_beats_european(lsm):
    euro = bs_price(100, 100, 1.0, 0.10, 0.0, 0.20, "put")
    assert lsm["price"] > euro + 3 * lsm["std_error"]


def test_two_pass_reports_both_estimates(lsm):
    d = lsm["diagnostics"]
    assert d["two_pass"] is True
    assert np.isfinite(d["in_sample_price"])
    assert d["n_fit_paths"] + d["n_price_paths"] == 60_000


def test_laguerre_conditioning_beats_raw_monomials():
    lag = lsm_price(G, 100, 0.10, 0.0, 1.0, PUT, n_steps=25, n_paths=30_000,
                    order=3, basis="laguerre", seed=5)
    mono = lsm_price(G, 100, 0.10, 0.0, 1.0, PUT, n_steps=25, n_paths=30_000,
                     order=3, basis="monomial", seed=5)
    assert (mono["diagnostics"]["design_cond_max"]
            > 100 * lag["diagnostics"]["design_cond_max"])
    # both still price sanely (SVD least squares is doing real work for
    # the monomials)
    assert abs(lag["price"] - mono["price"]) < 0.15


def test_design_matrix_shapes_and_basis_guard():
    X = design_matrix(np.array([80.0, 100.0, 120.0]), 100.0, 3, "laguerre")
    assert X.shape == (3, 5)
    assert np.allclose(X[:, 0], 1.0)
    with pytest.raises(InputValidationError):
        design_matrix(np.array([1.0]), 100.0, 3, "chebyshev")


def test_numba_forward_pass_matches_numpy_exactly():
    numba = pytest.importorskip("numba")  # noqa: F841
    a = lsm_price(G, 100, 0.10, 0.0, 1.0, PUT, n_steps=25, n_paths=30_000,
                  order=3, seed=11, use_numba=False)
    b = lsm_price(G, 100, 0.10, 0.0, 1.0, PUT, n_steps=25, n_paths=30_000,
                  order=3, seed=11, use_numba=True)
    assert b["diagnostics"]["numba_used"] is True
    assert a["price"] == pytest.approx(b["price"], abs=1e-12)


def test_value_method_dual_is_valid_but_looser(lsm):
    up_s, se_s, _ = andersen_broadie_upper(
        G, 100, 0.10, 0.0, PUT, lsm["coeffs"], lsm["times"],
        order=3, n_outer=300, n_inner=128, seed=7, method="subsim")
    up_v, se_v, _ = andersen_broadie_upper(
        G, 100, 0.10, 0.0, PUT, lsm["coeffs"], lsm["times"],
        order=3, n_outer=300, n_inner=128, seed=7, method="value",
        value_coeffs=lsm["value_coeffs"])
    assert up_v + 3 * se_v >= TREE  # still an upper bound
    assert up_v > lsm["price"]
    # the one-step value-readout martingale is the weaker construction
    assert up_v + se_v > up_s - se_s


def test_dual_coefficient_order_mismatch_raises(lsm):
    with pytest.raises(InputValidationError):
        andersen_broadie_upper(G, 100, 0.10, 0.0, PUT, lsm["coeffs"],
                               lsm["times"], order=5, n_outer=64, n_inner=8)


def test_lsm_input_guards():
    with pytest.raises(InputValidationError):  # Heston needs (S, v) basis
        lsm_price(Heston(2, 0.04, 0.3, -0.7, 0.04), 100, 0.05, 0.0, 1.0, PUT)
    with pytest.raises(InputValidationError):
        lsm_price(G, 100, 0.05, 0.0, 1.0, PUT, n_steps=1)


def test_engine_exercise_style_guards():
    mkt = MarketData(100.0, 0.10, 0.0)
    with pytest.raises(InputValidationError):
        LongstaffSchwartzEngine(G).price(vanilla("put", 100.0, 1.0), mkt)
    with pytest.raises(InputValidationError):
        MonteCarloEngine(G, n_paths=1024).price(
            vanilla("put", 100.0, 1.0, "american"), mkt)


def test_engine_end_to_end_with_dual():
    mkt = MarketData(100.0, 0.10, 0.0)
    res = LongstaffSchwartzEngine(
        G, n_paths=40_000, n_steps=25, seed=3, dual=True,
        n_outer=200, n_inner=96,
    ).price(vanilla("put", 100.0, 1.0, "american"), mkt)
    d = res.diagnostics
    assert d["duality_gap"] == pytest.approx(d["upper_bound"] - res.price, abs=1e-12)
    assert res.price - 3 * res.std_error <= TREE
    assert d["upper_bound"] + 3 * d["upper_std_error"] >= TREE
