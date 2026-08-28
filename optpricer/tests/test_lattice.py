"""Part 2 validation: lattices.

The convergence tests FIT the error exponent on a log-log grid rather than
eyeballing: regress log|err| on log N and assert the slope lands in the
theoretically expected band. CRR is O(1/N) but oscillates with N's parity
and how nodes straddle the strike, so the slope band is wide and N is kept
to even powers of two; Leisen-Reimer centers the tree on the strike by
construction, killing the oscillation, and should show clean O(1/N^2) on
odd N.
"""
import math

import numpy as np
import pytest

from optpricer.analytic import bs_greeks, bs_price
from optpricer.lattice import binomial_price, richardson, trinomial_price
from optpricer.payoffs import VanillaPayoff
from optpricer.types import InputValidationError, OptionType

S, K, T, R, Q, SIG = 100.0, 105.0, 1.0, 0.05, 0.02, 0.25
CALL = VanillaPayoff(OptionType.CALL, K)
PUT = VanillaPayoff(OptionType.PUT, K)
BS_REF = bs_price(S, K, T, R, Q, SIG, "call")


def _fit_slope(Ns, errs):
    return float(np.polyfit(np.log(Ns), np.log(np.abs(errs)), 1)[0])


def test_crr_convergence_rate_order_one():
    Ns = np.array([64, 128, 256, 512, 1024])
    errs = [binomial_price(S, R, Q, T, SIG, CALL, int(n), "crr")["price"] - BS_REF
            for n in Ns]
    slope = _fit_slope(Ns, errs)
    assert -1.35 < slope < -0.7, f"CRR slope {slope:.2f} outside O(1/N) band"


def test_lr_convergence_rate_order_two_and_monotone():
    Ns = np.array([25, 51, 101, 201, 401])
    errs = np.array(
        [binomial_price(S, R, Q, T, SIG, CALL, int(n), "lr")["price"] - BS_REF
         for n in Ns]
    )
    slope = _fit_slope(Ns, errs)
    assert slope < -1.7, f"LR slope {slope:.2f}, expected ~-2"
    assert np.all(np.diff(np.abs(errs)) < 0), "LR errors should shrink monotonically"
    assert abs(errs[-1]) < 5e-5


def test_lr_much_more_accurate_than_crr_at_equal_steps():
    n = 201
    e_crr = abs(binomial_price(S, R, Q, T, SIG, CALL, n, "crr")["price"] - BS_REF)
    e_lr = abs(binomial_price(S, R, Q, T, SIG, CALL, n, "lr")["price"] - BS_REF)
    assert e_lr < e_crr / 20


def test_trinomial_prices_european_correctly():
    p = trinomial_price(S, R, Q, T, SIG, CALL, 400, american=False)["price"]
    assert p == pytest.approx(BS_REF, abs=2e-3)


def test_richardson_extrapolation_helps_when_error_is_smooth():
    """2 V(2N) - V(N) cancels the leading a/N term ONLY if the error really
    behaves like a/N + o(1/N). At-the-money CRR does (the strike sits on the
    lattice's center line for every N, so no parity oscillation): gains of
    100x+. Off-center strikes oscillate with N and extrapolation amplifies
    the wiggle instead -- the documented "when it helps" boundary, also
    plotted in the convergence study."""
    atm = VanillaPayoff(OptionType.CALL, 100.0)
    ref = bs_price(100.0, 100.0, T, R, Q, SIG, "call")

    def f_atm(n):
        return binomial_price(100.0, R, Q, T, SIG, atm, n, "crr")["price"]

    plain = abs(f_atm(512) - ref)
    extra = abs(richardson(f_atm, 256) - ref)
    assert extra < plain / 50

    def f_off(n):  # K = 105: oscillatory error, extrapolation backfires
        return binomial_price(S, R, Q, T, SIG, CALL, n, "crr")["price"]

    plain_off = abs(f_off(512) - BS_REF)
    extra_off = abs(richardson(f_off, 256) - BS_REF)
    assert extra_off > plain_off  # deterministic given the lattice arithmetic


def test_crr_probability_guard_raises_with_actionable_message():
    # dt so large vs sigma that p leaves (0, 1)
    with pytest.raises(InputValidationError) as ei:
        binomial_price(100, 0.40, 0.0, 5.0, 0.01, CALL, 2, "crr")
    msg = str(ei.value)
    assert "step" in msg.lower() or "dt" in msg.lower()


def test_lr_even_step_coerced_to_odd_and_recorded():
    out = binomial_price(S, R, Q, T, SIG, CALL, 100, "lr")
    assert out["diagnostics"]["steps"] == 101
    assert out["diagnostics"]["lr_coerced_to_odd"] is True


def test_american_geq_european_all_methods():
    for method in ("crr", "lr"):
        eu = binomial_price(S, R, Q, T, SIG, PUT, 301, method, american=False)["price"]
        am = binomial_price(S, R, Q, T, SIG, PUT, 301, method, american=True)["price"]
        assert am >= eu - 1e-12
    eu = trinomial_price(S, R, Q, T, SIG, PUT, 301, american=False)["price"]
    am = trinomial_price(S, R, Q, T, SIG, PUT, 301, american=True)["price"]
    assert am >= eu - 1e-12


def test_methods_cross_agree_on_american_put():
    a = binomial_price(100, 0.10, 0.0, 1.0, 0.20, PUT_ATM := VanillaPayoff(
        OptionType.PUT, 100.0), 1001, "crr", american=True)["price"]
    b = binomial_price(100, 0.10, 0.0, 1.0, 0.20, PUT_ATM, 1001, "lr",
                       american=True)["price"]
    c = trinomial_price(100, 0.10, 0.0, 1.0, 0.20, PUT_ATM, 1001,
                        american=True)["price"]
    assert a == pytest.approx(b, abs=3e-3)
    assert b == pytest.approx(c, abs=3e-3)
    assert b == pytest.approx(4.8159, abs=2e-3)  # benchmark value


def test_no_early_exercise_for_call_without_dividends():
    # classic result: American call, q = 0, is worth the European call
    c = VanillaPayoff(OptionType.CALL, 100.0)
    eu = binomial_price(100, 0.06, 0.0, 1.0, 0.25, c, 501, "lr", american=False)
    am = binomial_price(100, 0.06, 0.0, 1.0, 0.25, c, 501, "lr", american=True)
    assert am["price"] == pytest.approx(eu["price"], abs=1e-10)


# ------------------------------------------------------------------ boundary
def test_put_boundary_terminal_limit_q_zero():
    out = binomial_price(100, 0.10, 0.0, 1.0, 0.20,
                         VanillaPayoff(OptionType.PUT, 100.0),
                         800, "crr", american=True, return_boundary=True)
    tb, sb = out["boundary"]
    assert len(tb) > 100
    # crossing interpolation is accurate to one NODE SPACING; near expiry the
    # continuation surface is steep and the estimate can poke one node past
    # the theoretical bound. gap = K (e^{sigma sqrt(dt)} - 1).
    gap = 100.0 * (math.exp(0.20 * math.sqrt(1.0 / 800)) - 1.0)
    assert np.all(sb <= 100.0 + 1.01 * gap)
    # S*(T-) -> K * min(1, r/q) = K when q = 0
    assert sb[-1] == pytest.approx(100.0, abs=1e-9)
    # boundary should broadly rise toward expiry (allow tree wiggle)
    assert sb[-1] >= sb[len(sb) // 4] - 0.5


def test_put_boundary_terminal_limit_q_greater_than_r():
    # q = 15% > r = 10%: S*(T-) = K * r / q, NOT K
    out = binomial_price(100, 0.10, 0.15, 1.0, 0.25,
                         VanillaPayoff(OptionType.PUT, 100.0),
                         800, "crr", american=True, return_boundary=True)
    _, sb = out["boundary"]
    assert sb[-1] == pytest.approx(100.0 * 0.10 / 0.15, rel=1e-9)


def test_call_boundary_exists_only_with_dividends():
    c = VanillaPayoff(OptionType.CALL, 100.0)
    out = binomial_price(100, 0.05, 0.08, 1.0, 0.25, c, 800, "crr",
                         american=True, return_boundary=True)
    tb, sb = out["boundary"]
    assert len(tb) > 50
    gap = 100.0 * (math.exp(0.25 * math.sqrt(1.0 / 800)) - 1.0)  # one node
    assert np.all(sb >= 100.0 - 1.01 * gap)
    # S*(T-) = K * max(1, r/q) = K here since r < q
    assert sb[-1] == pytest.approx(100.0, abs=1e-9)


# ------------------------------------------------------------------ greeks
def test_tree_greeks_match_analytic_european():
    g_ref = bs_greeks(S, K, T, R, Q, SIG, "call")
    out = binomial_price(S, R, Q, T, SIG, CALL, 2001, "lr", american=False)
    g = out["greeks"]
    assert g["delta"] == pytest.approx(g_ref["delta"], abs=5e-5)
    assert g["gamma"] == pytest.approx(g_ref["gamma"], abs=5e-4)
    out_crr = binomial_price(S, R, Q, T, SIG, CALL, 2000, "crr", american=False)
    assert out_crr["greeks"]["theta"] == pytest.approx(g_ref["theta"], abs=5e-3)
