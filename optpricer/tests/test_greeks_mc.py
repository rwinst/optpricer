"""Part 4 validation: Monte Carlo Greeks.

Three estimators, three regimes:
* pathwise -- unbiased when the payoff is Lipschitz in the parameter
  (dominated convergence lets d/dθ pass the expectation); lowest variance;
  SILENTLY WRONG for discontinuous payoffs, which the digital test
  demonstrates rather than asserts away.
* likelihood-ratio -- differentiates the DENSITY, so the payoff can be
  arbitrary (digitals fine); price is higher variance.
* common-random-numbers finite differences -- same seed on both bumps so
  the noise cancels in the difference; without CRN the FD variance is
  O(1/h^2) and useless.
"""
import numpy as np
import pytest

from optpricer.analytic import bs_greeks
from optpricer.mc.greeks import digital_call_analytic, mc_delta_vega

CASE = dict(S0=100.0, K=105.0, T=0.75, r=0.05, q=0.02, sigma=0.25)
REF = bs_greeks(CASE["S0"], CASE["K"], CASE["T"], CASE["r"], CASE["q"],
                CASE["sigma"], "call")


@pytest.mark.parametrize("method", ["pathwise", "likelihood_ratio", "crn_fd"])
def test_vanilla_delta_and_vega_match_analytic(method):
    est = mc_delta_vega(method=method, n_paths=200_000, seed=101, **CASE)
    for greek in ("delta", "vega"):
        e = est[greek]
        assert abs(e.value - REF[greek]) < 4 * max(e.std_error, 1e-6), (
            f"{method} {greek}: {e.value:.5f} vs {REF[greek]:.5f} "
            f"(SE {e.std_error:.5f})"
        )
        lo, hi = e.ci()
        assert lo < e.value < hi


def test_likelihood_ratio_pays_in_variance():
    pw = mc_delta_vega(method="pathwise", n_paths=50_000, seed=7, **CASE)
    lr = mc_delta_vega(method="likelihood_ratio", n_paths=50_000, seed=7, **CASE)
    assert lr["delta"].std_error > 2 * pw["delta"].std_error


def test_digital_lr_works_pathwise_fails():
    """The advertised failure, demonstrated: a cash-or-nothing payoff has
    zero derivative almost everywhere, so pathwise returns (an honest) 0
    while the true delta is far outside any confidence band; LR, which
    never differentiates the payoff, nails it."""
    _, truth_delta = digital_call_analytic(CASE["S0"], CASE["K"], CASE["T"],
                                           CASE["r"], CASE["q"], CASE["sigma"])
    lr = mc_delta_vega(method="likelihood_ratio", payoff_kind="digital",
                       n_paths=400_000, seed=31, **CASE)
    assert abs(lr["delta"].value - truth_delta) < 4 * lr["delta"].std_error
    pw = mc_delta_vega(method="pathwise", payoff_kind="digital",
                       n_paths=50_000, seed=31, **CASE)
    assert pw["delta"].value == 0.0
    assert abs(truth_delta - pw["delta"].value) > 10 * lr["delta"].std_error


def test_crn_fd_digital_matches_analytic():
    # CRN-FD handles digitals too (the bump-difference is a scaled
    # indicator-difference: noisy but unbiased up to O(h^2))
    _, truth_delta = digital_call_analytic(CASE["S0"], CASE["K"], CASE["T"],
                                           CASE["r"], CASE["q"], CASE["sigma"])
    est = mc_delta_vega(method="crn_fd", payoff_kind="digital",
                        n_paths=400_000, seed=13, fd_bump_rel=5e-3, **CASE)
    assert abs(est["delta"].value - truth_delta) < max(
        4 * est["delta"].std_error, 2e-3)


def test_reproducible():
    a = mc_delta_vega(method="pathwise", n_paths=20_000, seed=5, **CASE)
    b = mc_delta_vega(method="pathwise", n_paths=20_000, seed=5, **CASE)
    assert a["delta"].value == b["delta"].value
