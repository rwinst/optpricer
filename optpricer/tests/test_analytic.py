"""Part 1 validation: BSM prices, Greeks, Black-76, edge cases.

Greeks are validated two independent ways:
* high-order central finite differences of the price (step tuned for
  float64: h ~ eps^{1/3} scale),
* COMPLEX-STEP differentiation: for an analytic f, Im f(x + ih)/h equals
  f'(x) with NO subtractive cancellation, so h can be 1e-20 and the result
  is exact to machine precision. This requires evaluating BSM at complex
  spot, which works because scipy.special.erf accepts complex arguments;
  if the installed scipy ever drops that, the test skips itself.
"""
import math

import numpy as np
import pytest
import scipy.special as sp

from optpricer.analytic import black76_greeks, black76_price, bs_greeks, bs_price
from optpricer.types import InputValidationError

# ---------------------------------------------------------------- pinned refs
HAUG_CASES = [
    # (S, K, T, r, q, sigma, type, reference)
    (60.0, 65.0, 0.25, 0.08, 0.00, 0.30, "call", 2.1334),   # Haug/Hull classic
    (100.0, 95.0, 0.50, 0.10, 0.05, 0.20, "put", 2.4648),   # Haug GBSM example
]


@pytest.mark.parametrize("S,K,T,r,q,sig,ot,ref", HAUG_CASES)
def test_published_reference_values(S, K, T, r, q, sig, ot, ref):
    assert bs_price(S, K, T, r, q, sig, ot) == pytest.approx(ref, abs=1e-3)


def test_black76_published_value():
    # Haug: futures option, F=19, K=19, T=0.75, r=10%, sigma=28% -> 1.7011
    assert black76_price(19.0, 19.0, 0.75, 0.10, 0.28, "call") == pytest.approx(
        1.7011, abs=1e-3
    )


# ---------------------------------------------------------------- parity
def test_put_call_parity_machine_precision():
    rng = np.random.default_rng(0)
    for _ in range(200):
        S = float(rng.uniform(20, 300))
        K = float(rng.uniform(20, 300))
        T = float(rng.uniform(0.05, 3.0))
        r = float(rng.uniform(-0.02, 0.12))
        q = float(rng.uniform(0.0, 0.08))
        sig = float(rng.uniform(0.05, 0.9))
        c = bs_price(S, K, T, r, q, sig, "call")
        p = bs_price(S, K, T, r, q, sig, "put")
        lhs = c - p
        rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
        assert lhs == pytest.approx(rhs, abs=5e-12 * max(1.0, S, K))


# ---------------------------------------------------------------- edge cases
def test_T_zero_is_intrinsic_no_nan():
    assert bs_price(105.0, 100.0, 0.0, 0.05, 0.02, 0.2, "call") == pytest.approx(5.0)
    assert bs_price(95.0, 100.0, 0.0, 0.05, 0.02, 0.2, "call") == 0.0
    assert bs_price(95.0, 100.0, 0.0, 0.05, 0.02, 0.2, "put") == pytest.approx(5.0)
    g = bs_greeks(105.0, 100.0, 0.0, 0.05, 0.02, 0.2, "call")
    assert all(np.isfinite(v) for v in g.values())
    assert g["delta"] == pytest.approx(1.0)  # e^{-q*0} * 1


def test_sigma_zero_is_discounted_forward_intrinsic_no_nan():
    S, K, T, r, q = 100.0, 100.0, 2.0, 0.05, 0.01
    F = S * math.exp((r - q) * T)
    expect = math.exp(-r * T) * max(F - K, 0.0)
    assert bs_price(S, K, T, r, q, 0.0, "call") == pytest.approx(expect, rel=1e-12)
    g = bs_greeks(S, K, T, r, q, 0.0, "call")
    assert all(np.isfinite(v) for v in g.values())
    assert g["delta"] == pytest.approx(math.exp(-q * T))  # forward ITM here
    assert g["gamma"] == 0.0 and g["vega"] == 0.0
    # sigma=0 put that is forward-OTM
    assert bs_price(S, K, T, r, q, 0.0, "put") == 0.0


def test_deep_itm_no_nan_converges_to_forward_parity():
    S, K, T, r, q, sig = 1e4, 100.0, 1.0, 0.05, 0.02, 0.2
    c = bs_price(S, K, T, r, q, sig, "call")
    assert np.isfinite(c)
    assert c == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), rel=1e-12)
    g = bs_greeks(S, K, T, r, q, sig, "call")
    assert g["delta"] == pytest.approx(math.exp(-q * T), rel=1e-10)


def test_deep_otm_positive_finite_and_monotone():
    # strikes far above spot: prices must stay finite, > 0, and decreasing
    Ks = np.array([500.0, 1e3, 1e4, 1e5])
    prices = bs_price(100.0, Ks, 1.0, 0.02, 0.0, 0.2, "call")
    assert np.all(np.isfinite(prices))
    assert np.all(prices > 0.0)
    assert np.all(np.diff(prices) < 0.0)
    # so deep the naive difference would be pure cancellation noise
    tiny = bs_price(100.0, 1e5, 1.0, 0.02, 0.0, 0.2, "call")
    assert 0.0 < tiny < 1e-100


def test_input_validation_fails_fast():
    with pytest.raises(InputValidationError):
        bs_price(-1.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call")
    with pytest.raises(InputValidationError):
        bs_price(100.0, 100.0, -0.5, 0.05, 0.0, 0.2, "call")
    with pytest.raises(InputValidationError):
        bs_price(100.0, np.nan, 1.0, 0.05, 0.0, 0.2, "call")


# ---------------------------------------------------------------- greeks
CASE = dict(S=100.0, K=105.0, T=0.75, r=0.05, q=0.02, sig=0.25)


def _price(ot, **over):
    a = {**CASE, **over}
    return bs_price(a["S"], a["K"], a["T"], a["r"], a["q"], a["sig"], ot)


@pytest.mark.parametrize("ot", ["call", "put"])
def test_first_order_greeks_vs_central_differences(ot):
    g = bs_greeks(CASE["S"], CASE["K"], CASE["T"], CASE["r"], CASE["q"],
                  CASE["sig"], ot)
    h = 1e-4
    fd = {
        "delta": (_price(ot, S=CASE["S"] * (1 + h)) - _price(ot, S=CASE["S"] * (1 - h)))
        / (2 * h * CASE["S"]),
        "vega": (_price(ot, sig=CASE["sig"] + h) - _price(ot, sig=CASE["sig"] - h))
        / (2 * h),
        "rho": (_price(ot, r=CASE["r"] + h) - _price(ot, r=CASE["r"] - h)) / (2 * h),
        # theta convention: dV/dt = -dV/dT
        "theta": -(_price(ot, T=CASE["T"] + h) - _price(ot, T=CASE["T"] - h))
        / (2 * h),
    }
    for k, v in fd.items():
        assert g[k] == pytest.approx(v, rel=2e-6, abs=2e-7), k
    gamma_fd = (
        _price(ot, S=CASE["S"] + 0.05) - 2 * _price(ot) + _price(ot, S=CASE["S"] - 0.05)
    ) / 0.05**2
    assert g["gamma"] == pytest.approx(gamma_fd, rel=5e-5)


@pytest.mark.parametrize("ot", ["call", "put"])
def test_second_order_greeks_vs_differences_of_greeks(ot):
    a = CASE
    g = bs_greeks(a["S"], a["K"], a["T"], a["r"], a["q"], a["sig"], ot)
    h = 1e-5

    def gr(name, **over):
        aa = {**a, **over}
        return bs_greeks(aa["S"], aa["K"], aa["T"], aa["r"], aa["q"], aa["sig"], ot)[name]

    vanna_fd = (gr("delta", sig=a["sig"] + h) - gr("delta", sig=a["sig"] - h)) / (2 * h)
    volga_fd = (gr("vega", sig=a["sig"] + h) - gr("vega", sig=a["sig"] - h)) / (2 * h)
    charm_fd = -(gr("delta", T=a["T"] + h) - gr("delta", T=a["T"] - h)) / (2 * h)
    speed_fd = (gr("gamma", S=a["S"] + 1e-3) - gr("gamma", S=a["S"] - 1e-3)) / 2e-3
    assert g["vanna"] == pytest.approx(vanna_fd, rel=1e-5)
    assert g["volga"] == pytest.approx(volga_fd, rel=1e-5)
    assert g["charm"] == pytest.approx(charm_fd, rel=1e-5)
    assert g["speed"] == pytest.approx(speed_fd, rel=1e-4)


def _complex_erf_supported() -> bool:
    try:
        return bool(np.isfinite(complex(sp.erf(0.3 + 0.1j)).real))
    except (TypeError, ValueError):
        return False


@pytest.mark.skipif(not _complex_erf_supported(),
                    reason="scipy.special.erf lacks complex support here")
@pytest.mark.parametrize("ot,sgn", [("call", 1.0), ("put", -1.0)])
def test_delta_and_vega_by_complex_step(ot, sgn):
    """Im f(x + i h)/h == f'(x) to machine precision -- no cancellation."""
    a = CASE

    def ndtr_c(z):
        return 0.5 * (1.0 + sp.erf(z / np.sqrt(2.0)))

    def price_c(S, sig):
        volT = sig * np.sqrt(a["T"])
        d1 = (np.log(S / a["K"]) + (a["r"] - a["q"] + 0.5 * sig**2) * a["T"]) / volT
        d2 = d1 - volT
        call = (S * np.exp(-a["q"] * a["T"]) * ndtr_c(d1)
                - a["K"] * np.exp(-a["r"] * a["T"]) * ndtr_c(d2))
        if sgn > 0:
            return call
        return call - S * np.exp(-a["q"] * a["T"]) + a["K"] * np.exp(-a["r"] * a["T"])

    h = 1e-20
    delta_cs = np.imag(price_c(a["S"] + 1j * h, a["sig"])) / h
    vega_cs = np.imag(price_c(a["S"], a["sig"] + 1j * h)) / h
    g = bs_greeks(a["S"], a["K"], a["T"], a["r"], a["q"], a["sig"], ot)
    assert g["delta"] == pytest.approx(delta_cs, rel=1e-12, abs=1e-13)
    assert g["vega"] == pytest.approx(vega_cs, rel=1e-12)


def test_black76_rho_is_minus_T_times_price():
    F, K, T, r, sig = 19.0, 20.0, 0.75, 0.10, 0.28
    p = black76_price(F, K, T, r, sig, "call")
    g = black76_greeks(F, K, T, r, sig, "call")
    assert g["rho"] == pytest.approx(-T * p, rel=1e-12)
    # finite-difference confirmation of the full dV/dr channel
    h = 1e-6
    fd = (black76_price(F, K, T, r + h, sig, "call")
          - black76_price(F, K, T, r - h, sig, "call")) / (2 * h)
    assert g["rho"] == pytest.approx(fd, rel=1e-5)


def test_vectorized_and_scalar_shapes():
    Ks = np.array([90.0, 100.0, 110.0])
    out = bs_price(100.0, Ks, 1.0, 0.05, 0.0, 0.2, "call")
    assert out.shape == (3,)
    assert np.all(np.diff(out) < 0)
    assert isinstance(bs_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call"), float)
