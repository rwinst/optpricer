"""Part 5 validation: models and semi-analytic cross-checks.

The QE-vs-characteristic-function tests are the point of the whole
exercise: two INDEPENDENT implementations of Heston -- a discretization
scheme and a Fourier inversion -- must agree within Monte Carlo noise.
Shared bugs between two such different code paths are implausible, so
agreement here is strong evidence both are right.
"""
import math
import warnings

import numpy as np
import pytest

from optpricer.analytic import bs_price, heston_cf, heston_price, merton_price
from optpricer.models import GBM, Heston, Merton, make_rng
from optpricer.types import InputValidationError


# ------------------------------------------------------------------ GBM
def test_gbm_exact_martingale():
    """Discounted (carry-adjusted) spot must be a martingale to sampling
    noise -- the scheme is EXACT, so any drift is a bug, not bias."""
    g = GBM(0.35)
    times = np.array([0.0, 0.7, 1.3])
    paths = g.sample_paths(100.0, 0.06, 0.01, times, 200_000, make_rng(1))
    for j, t in enumerate(times[1:], start=1):
        x = paths[:, j] * math.exp(-(0.06 - 0.01) * t)
        z = (x.mean() - 100.0) / (x.std(ddof=1) / math.sqrt(x.shape[0]))
        assert abs(z) < 4.0


def test_gbm_terminal_distribution_moments():
    g = GBM(0.25)
    times = np.array([0.0, 2.0])
    paths = g.sample_paths(100.0, 0.03, 0.0, times, 300_000, make_rng(2))
    logs = np.log(paths[:, 1] / 100.0)
    mu = (0.03 - 0.5 * 0.25**2) * 2.0
    sd = 0.25 * math.sqrt(2.0)
    assert logs.mean() == pytest.approx(mu, abs=4 * sd / math.sqrt(300_000))
    assert logs.std(ddof=1) == pytest.approx(sd, rel=0.01)


def test_path_reproducibility():
    g = GBM(0.2)
    times = np.linspace(0, 1, 5)
    a = g.sample_paths(100, 0.05, 0.0, times, 100, make_rng(9))
    b = g.sample_paths(100, 0.05, 0.0, times, 100, make_rng(9))
    np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------ Heston CF
HK = dict(S=100.0, K=100.0, T=1.0, r=0.03, q=0.0,
          kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.04)


def test_cf_at_minus_i_equals_forward():
    """psi(-i) = E[S_T] = F: the sharpest single identity a CF
    implementation can satisfy."""
    F = HK["S"] * math.exp((HK["r"] - HK["q"]) * HK["T"])
    val = heston_cf(-1j, HK["S"], HK["T"], HK["r"], HK["q"], HK["kappa"],
                    HK["theta"], HK["xi"], HK["rho"], HK["v0"])
    assert abs(val - F) / F < 1e-12


def test_heston_reduces_to_bs_as_vol_of_vol_vanishes():
    p = heston_price(HK["S"], HK["K"], HK["T"], HK["r"], HK["q"], HK["kappa"],
                     HK["theta"], 1e-4, 0.0, HK["theta"], "call")
    ref = bs_price(HK["S"], HK["K"], HK["T"], HK["r"], HK["q"],
                   math.sqrt(HK["theta"]), "call")
    assert p == pytest.approx(ref, abs=5e-3)


def test_heston_put_call_parity():
    c = heston_price(HK["S"], HK["K"], HK["T"], HK["r"], HK["q"], HK["kappa"],
                     HK["theta"], HK["xi"], HK["rho"], HK["v0"], "call")
    p = heston_price(HK["S"], HK["K"], HK["T"], HK["r"], HK["q"], HK["kappa"],
                     HK["theta"], HK["xi"], HK["rho"], HK["v0"], "put")
    rhs = (HK["S"] * math.exp(-HK["q"] * HK["T"])
           - HK["K"] * math.exp(-HK["r"] * HK["T"]))
    assert (c - p) == pytest.approx(rhs, abs=1e-10)


def test_heston_reference_value_pinned():
    # cross-checked against QE simulation in this suite; pins regression
    p = heston_price(HK["S"], HK["K"], HK["T"], HK["r"], HK["q"], HK["kappa"],
                     HK["theta"], HK["xi"], HK["rho"], HK["v0"], "call")
    assert p == pytest.approx(9.2425, abs=2e-3)


# ------------------------------------------------------------------ Heston QE
def test_qe_matches_cf_baseline():
    h = Heston(**{k: HK[k] for k in ("kappa", "theta", "xi", "rho", "v0")})
    times = np.linspace(0, HK["T"], 33)
    paths = h.sample_paths(HK["S"], HK["r"], HK["q"], times, 80_000, make_rng(3))
    disc = math.exp(-HK["r"] * HK["T"])
    pay = disc * np.maximum(paths[:, -1] - HK["K"], 0.0)
    ref = heston_price(HK["S"], HK["K"], HK["T"], HK["r"], HK["q"], HK["kappa"],
                       HK["theta"], HK["xi"], HK["rho"], HK["v0"], "call")
    se = pay.std(ddof=1) / math.sqrt(pay.size)
    assert abs(pay.mean() - ref) < max(4 * se, 0.04)


def test_qe_matches_cf_feller_violating_stress():
    """kappa=1, xi=1: 2*kappa*theta = 0.08 << xi^2 = 1 -- the variance
    process spends real time pinned near zero, exactly the regime QE's
    two-branch design exists for (and plain Euler falls apart in)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Feller warning is tested separately
        h = Heston(kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)
    times = np.linspace(0, 1.0, 65)
    paths = h.sample_paths(100.0, 0.03, 0.0, times, 80_000, make_rng(4))
    pay = math.exp(-0.03) * np.maximum(paths[:, -1] - 100.0, 0.0)
    ref = heston_price(100, 100, 1.0, 0.03, 0.0, 1.0, 0.04, 1.0, -0.9, 0.04, "call")
    se = pay.std(ddof=1) / math.sqrt(pay.size)
    assert abs(pay.mean() - ref) < max(4 * se, 0.06)


def test_qe_martingale_with_correction():
    h = Heston(kappa=2.0, theta=0.09, xi=0.5, rho=-0.5, v0=0.09)  # Feller ok
    times = np.linspace(0, 1.0, 17)
    paths = h.sample_paths(100.0, 0.05, 0.01, times, 150_000, make_rng(5))
    x = paths[:, -1] * math.exp(-(0.05 - 0.01) * 1.0)
    z = (x.mean() - 100.0) / (x.std(ddof=1) / math.sqrt(x.shape[0]))
    assert abs(z) < 4.0


def test_feller_violation_warns():
    with pytest.warns(UserWarning, match="[Ff]eller"):
        Heston(kappa=1.0, theta=0.04, xi=1.0, rho=-0.5, v0=0.04)


def test_heston_validation():
    with pytest.raises(InputValidationError):
        Heston(kappa=-1.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.04)
    with pytest.raises(InputValidationError):
        Heston(kappa=1.0, theta=0.04, xi=0.3, rho=-1.5, v0=0.04)


# ------------------------------------------------------------------ Merton
def test_merton_series_matches_mc():
    m = Merton(sigma=0.2, lam=0.5, mu_j=-0.1, sigma_j=0.25)
    ref, diag = merton_price(100, 100, 1.0, 0.05, 0.0, 0.2, 0.5, -0.1, 0.25, "call")
    assert diag["tail_bound"] < 1e-8
    times = np.array([0.0, 1.0])
    paths = m.sample_paths(100.0, 0.05, 0.0, times, 200_000, make_rng(6))
    pay = math.exp(-0.05) * np.maximum(paths[:, -1] - 100.0, 0.0)
    se = pay.std(ddof=1) / math.sqrt(pay.size)
    assert abs(pay.mean() - ref) < 4 * se


def test_merton_lambda_zero_degenerates_to_bs():
    p, diag = merton_price(100, 95, 0.7, 0.04, 0.01, 0.3, 0.0, -0.1, 0.2, "call")
    assert p == pytest.approx(bs_price(100, 95, 0.7, 0.04, 0.01, 0.3, "call"),
                              rel=1e-12)
    assert diag["n_terms"] == 1


def test_merton_martingale():
    m = Merton(sigma=0.2, lam=1.0, mu_j=-0.05, sigma_j=0.3)
    times = np.array([0.0, 0.5, 1.0])
    paths = m.sample_paths(100.0, 0.04, 0.0, times, 200_000, make_rng(8))
    x = paths[:, -1] * math.exp(-0.04)
    z = (x.mean() - 100.0) / (x.std(ddof=1) / math.sqrt(x.shape[0]))
    assert abs(z) < 4.0


def test_qe_xi_zero_is_deterministic_variance():
    """xi = 0 collapses Heston to time-varying-but-deterministic variance;
    the QE sampler must take its exact deterministic branch, and the price
    must match BS at the equivalent integrated vol."""
    h = Heston(kappa=2.0, theta=0.09, xi=0.0, rho=0.0, v0=0.04)
    T, n = 1.0, 8
    times = np.linspace(0.0, T, n + 1)
    paths, v, _ = h.sample_paths(100.0, 0.03, 0.0, times, 40_000, make_rng(11),
                                 return_variance=True)
    # deterministic v: zero cross-sectional spread at every date
    assert float(np.max(v.std(axis=0))) < 1e-12
    # integrated variance under the piecewise scheme -> equivalent BS vol
    dts = np.diff(times)
    var_int = float(np.sum(0.5 * (v[0, :-1] + v[0, 1:]) * dts))
    sig_eq = math.sqrt(var_int / T)
    pay = math.exp(-0.03 * T) * np.maximum(paths[:, -1] - 100.0, 0.0)
    se = pay.std(ddof=1) / math.sqrt(pay.size)
    assert abs(pay.mean() - bs_price(100, 100, T, 0.03, 0.0, sig_eq, "call")) \
        < 4 * se


def test_qe_return_variance_shapes():
    h = Heston(kappa=2.0, theta=0.09, xi=0.5, rho=-0.3, v0=0.09)
    times = np.linspace(0, 1, 5)
    S, v, qe_diag = h.sample_paths(100, 0.02, 0.0, times, 64, make_rng(12),
                                   return_variance=True)
    assert S.shape == v.shape == (64, 5)
    assert np.all(v >= 0.0)
    assert np.all(v[:, 0] == 0.09)
    assert qe_diag["qe_mc_fallback_steps"] >= 0


def test_merton_zero_maturity_grid_guard():
    m = Merton(sigma=0.2, lam=0.5, mu_j=-0.1, sigma_j=0.25)
    with pytest.raises(InputValidationError):
        m.sample_paths(100.0, 0.05, 0.0, np.array([0.0]), 10, make_rng(1))
