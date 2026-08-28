"""American options by Monte Carlo (Part 4): Longstaff-Schwartz lower bound
and Andersen-Broadie dual upper bound.

Longstaff-Schwartz (LSM)
------------------------
Backward through exercise dates, estimate the continuation value by
regressing realized discounted future cashflows on basis functions of the
current state, and exercise where intrinsic beats the fitted continuation.

**Regress on ITM paths only.** This is the single most-botched detail in
homemade LSM implementations, and Longstaff & Schwartz flag it themselves:
(1) the exercise decision only EXISTS where intrinsic > 0 -- an OTM path
cannot exercise, so it contributes no information about "exercise vs hold";
(2) OTM paths drag the least-squares fit toward matching continuation
values far from the boundary, distorting the fit exactly where the decision
is made (near the money); (3) with the payoff kink at K inside the fitting
region, low-order smooth bases fit visibly worse. Including OTM paths does
not bias the estimator per se (any measurable policy gives a valid lower
bound) -- it just yields a systematically WORSE policy, i.e. a lower lower
bound. Empirically it costs whole cents on the benchmark put.

**Basis: weighted Laguerre polynomials** e^{-x/2} L_k(x) on normalized
moneyness x = S/K (the original LSM choice), plus a constant. Raw
monomials in S = O(100) produce design matrices with condition numbers of
1e10+ at order 3-4 (columns 1, S, S^2, S^3 are nearly collinear on a
narrow ITM band); the exponentially weighted Laguerre family on x = O(1)
stays well-conditioned. Both bases are implemented; the convergence study
prints measured condition numbers side by side. The solver is SVD least
squares (numpy lstsq), which survives poor conditioning better than the
normal equations would -- but a good basis beats a good solver.

**LSM is LOW-biased, by construction.** The regression produces some
stopping rule tau-hat. The American value is the SUPREMUM over stopping
times; any specific, imperfect tau-hat therefore satisfies
E[discounted payoff at tau-hat] <= V_american. Two subtleties:
(1) evaluating the policy on the SAME paths used to fit it leaks
"foresight" through the fitted coefficients (they have seen each path's
future) and can push the estimate UP, contaminating the clean inequality;
(2) the fix -- and this library's default (two_pass=True) -- is to fit the
policy on one path set and price it on an INDEPENDENT set, restoring the
strict low-bias guarantee. The in-sample estimate is still reported in
diagnostics. The headline price is a LOWER bound and the API says so
(diagnostics['bias'] = 'low').

Andersen-Broadie dual upper bound
---------------------------------
Duality (Rogers 2002; Haugh-Kogan 2004): for ANY martingale M with M_0 = 0,
    V_0 <= E[ max_k ( h~_k - M_k ) ],
where h~_k is the discounted payoff. Proof sketch: for any stopping time
tau, E[h~_tau] = E[h~_tau - M_tau] (optional stopping) <= E[max_k(h~_k -
M_k)]; take sup over tau. Equality holds at the Doob martingale of the
true discounted value process. Andersen-Broadie (2004): build M from the
LSM approximation. With v~_k = e^{-r t_k} max(h_k, C-hat_k) the discounted
approximate value,
    M_k = sum_{j<=k} [ v~_j - E[ v~_j | F_{t_{j-1}} ] ],
estimating each conditional expectation by n_inner one-step nested
simulations from the outer path's state. The better the LSM value
approximation, the closer M is to the Doob martingale and the tighter the
bound: a WIDE duality gap is a direct, quantitative diagnostic that the
regression basis is too weak. The gap is reported, never hidden.

Finite n_inner adds noise to M; by Jensen's inequality noise inside the
max only INCREASES the expectation, so the estimate remains a valid
(conservative) upper bound in expectation -- documented, with the n_inner
knob exposed.

Optional Numba: the forward policy-application pass has a @njit kernel
(use_numba=True). Honest report: the backward FIT is dominated by SVD
least-squares (LAPACK) which Numba cannot touch, and the numpy forward
pass is already vectorized; measured speedups are modest and printed in
the benchmark rather than promised here.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .analytic.black_scholes import bs_price
from .models import GBM, make_rng
from .types import InputValidationError

__all__ = ["lsm_price", "andersen_broadie_upper", "design_matrix"]

try:  # optional acceleration
    from numba import njit

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - environment without numba
    _HAVE_NUMBA = False

    def njit(*a, **k):  # type: ignore
        def wrap(f):
            return f
        return wrap if not (len(a) == 1 and callable(a[0])) else a[0]


# --------------------------------------------------------------------------- #
# Basis functions
# --------------------------------------------------------------------------- #
def _laguerre_columns(x: np.ndarray, order: int) -> np.ndarray:
    """[L_0(x), ..., L_order(x)] by the stable three-term recurrence
    L_{k+1} = ((2k+1-x) L_k - k L_{k-1}) / (k+1)."""
    cols = np.empty((x.size, order + 1))
    cols[:, 0] = 1.0
    if order >= 1:
        cols[:, 1] = 1.0 - x
    for k in range(1, order):
        cols[:, k + 1] = ((2 * k + 1 - x) * cols[:, k] - k * cols[:, k - 1]) / (k + 1)
    return cols


def design_matrix(S: np.ndarray, strike: float, order: int,
                  basis: str = "laguerre") -> np.ndarray:
    """LSM design matrix, (n, order+2).

    'laguerre': [1, e^{-x/2} L_0(x), ..., e^{-x/2} L_order(x)], x = S/K.
    'monomial': [1, S, S^2, ..., S^{order+1}] on RAW spot -- deliberately
    unnormalized, to demonstrate the conditioning failure described in the
    module docstring (the study measures cond numbers of both).
    """
    S = np.asarray(S, dtype=float)
    if basis == "laguerre":
        x = S / strike
        L = _laguerre_columns(x, order)
        W = np.exp(-0.5 * x)[:, None] * L
        return np.column_stack([np.ones_like(x), W])
    if basis == "monomial":
        return np.column_stack([S**k for k in range(order + 2)])
    raise InputValidationError(f"basis must be 'laguerre' or 'monomial', got {basis!r}")


# --------------------------------------------------------------------------- #
# Backward fit
# --------------------------------------------------------------------------- #
def _fit_policy(paths, times, payoff, r, order, basis):
    """Backward induction on training paths. Returns
    (coeffs, value_coeffs, in_sample_disc_cashflows, cond_numbers,
    exercise_frac).

    Two regressions per date, same target y (discounted future cashflows
    under the policy), different fitting sets:
    * ``coeffs`` -- ITM paths only. Drives the EXERCISE POLICY, which only
      ever consults the fit where intrinsic > 0 (inside the fitted region).
    * ``value_coeffs`` -- ALL paths. A global continuation-value readout for
      the Andersen-Broadie dual, which must evaluate the approximate value
      process at arbitrary states (including OTM ones an ITM-only fit was
      never trained on -- extrapolating it there produces garbage
      martingale increments and a uselessly wide upper bound; this
      library's test suite learned that the hard way, by construction).
    """
    n, m1 = paths.shape
    m = m1 - 1
    h = payoff.intrinsic(paths)
    cf = h[:, m].copy()
    tau = np.full(n, m, dtype=np.int64)
    coeffs: list[np.ndarray | None] = [None] * m1
    value_coeffs: list[np.ndarray | None] = [None] * m1
    conds: list[float] = []
    min_fit = max(4 * (order + 2), 32)
    for i in range(m - 1, 0, -1):
        y_all = cf * np.exp(-r * (times[tau] - times[i]))
        X_all = design_matrix(paths[:, i], payoff.strike, order, basis)
        value_coeffs[i], *_ = np.linalg.lstsq(X_all, y_all, rcond=None)
        itm = h[:, i] > 0.0
        n_itm = int(itm.sum())
        if n_itm < min_fit:
            continue  # too few ITM paths for a stable fit; never exercise here
        y = y_all[itm]
        X = X_all[itm]
        beta, _, _, sv = np.linalg.lstsq(X, y, rcond=None)
        conds.append(float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf)
        cont = X @ beta
        ex_local = h[itm, i] > cont
        idx = np.nonzero(itm)[0][ex_local]
        cf[idx] = h[idx, i]
        tau[idx] = i
        coeffs[i] = beta
    disc_cf = cf * np.exp(-r * times[tau])
    return coeffs, value_coeffs, disc_cf, conds, float((tau < m).mean())


# --------------------------------------------------------------------------- #
# Forward policy application (numpy and numba variants)
# --------------------------------------------------------------------------- #
def _apply_policy_numpy(paths, times, payoff, r, coeffs, order, basis):
    n, m1 = paths.shape
    m = m1 - 1
    h = payoff.intrinsic(paths)
    alive = np.ones(n, dtype=bool)
    pay = np.zeros(n)
    for i in range(1, m):
        beta = coeffs[i]
        if beta is None:
            continue
        cand = alive & (h[:, i] > 0.0)
        if not cand.any():
            continue
        X = design_matrix(paths[cand, i], payoff.strike, order, basis)
        cont = X @ beta
        ex = h[cand, i] > cont
        idx = np.nonzero(cand)[0][ex]
        pay[idx] = h[idx, i] * math.exp(-r * times[i])
        alive[idx] = False
    pay[alive] = h[alive, m] * math.exp(-r * times[m])
    return pay


@njit(cache=True)
def _apply_policy_numba_kernel(paths, times, strike, sign, r, coeff_mat,
                               has_coeff, order):  # pragma: no cover - numba
    n, m1 = paths.shape
    m = m1 - 1
    pay = np.zeros(n)
    for p in range(n):
        exercised = False
        for i in range(1, m):
            if not has_coeff[i]:
                continue
            S = paths[p, i]
            hi = sign * (S - strike)
            if hi <= 0.0:
                continue
            x = S / strike
            # weighted Laguerre features inline (same recurrence as above)
            cont = coeff_mat[i, 0]
            w = math.exp(-0.5 * x)
            lkm1 = 1.0
            cont += coeff_mat[i, 1] * w * lkm1
            if order >= 1:
                lk = 1.0 - x
                cont += coeff_mat[i, 2] * w * lk
                for k in range(1, order):
                    lkp1 = ((2 * k + 1 - x) * lk - k * lkm1) / (k + 1)
                    cont += coeff_mat[i, k + 2] * w * lkp1
                    lkm1 = lk
                    lk = lkp1
            if hi > cont:
                pay[p] = hi * math.exp(-r * times[i])
                exercised = True
                break
        if not exercised:
            hT = sign * (paths[p, m] - strike)
            pay[p] = (hT if hT > 0.0 else 0.0) * math.exp(-r * times[m])
    return pay


def _apply_policy(paths, times, payoff, r, coeffs, order, basis, use_numba):
    if use_numba and _HAVE_NUMBA and basis == "laguerre":
        m1 = len(times)
        p = order + 2
        coeff_mat = np.zeros((m1, p))
        has = np.zeros(m1, dtype=np.bool_)
        for i, b in enumerate(coeffs):
            if b is not None:
                coeff_mat[i, :] = b
                has[i] = True
        sign = 1.0 if payoff.option_type.value == "call" else -1.0
        return _apply_policy_numba_kernel(
            np.ascontiguousarray(paths), np.ascontiguousarray(times),
            float(payoff.strike), sign, float(r), coeff_mat, has, int(order)
        )
    return _apply_policy_numpy(paths, times, payoff, r, coeffs, order, basis)


# --------------------------------------------------------------------------- #
# Public LSM
# --------------------------------------------------------------------------- #
def lsm_price(
    model: GBM, S0: float, r: float, q: float, T: float, payoff,
    n_steps: int = 50, n_paths: int = 100_000, order: int = 3,
    basis: str = "laguerre", seed=None, two_pass: bool = True,
    use_numba: bool = False,
) -> dict:
    """LSM lower-bound price. Returns dict(price, std_error, coeffs, times,
    diagnostics). ``price`` is the out-of-sample (two-pass) estimate when
    two_pass=True -- a clean lower bound; the in-sample estimate rides along
    in diagnostics."""
    if not isinstance(model, GBM):
        raise InputValidationError(
            "lsm_price is implemented for GBM. Under Heston the Markov state "
            "is (S, v): a basis in S alone is model-inconsistent and the "
            "'lower bound' guarantee silently weakens. Extend the basis with "
            "variance features before trusting LSM there (see README)."
        )
    if not hasattr(payoff, "intrinsic"):
        raise InputValidationError("LSM needs an intrinsic-bearing payoff")
    if n_steps < 2:
        raise InputValidationError("n_steps must be >= 2 for early exercise")
    times = np.linspace(0.0, T, n_steps + 1)
    root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    ss_fit, ss_price = root.spawn(2)
    rng_fit, rng_price = make_rng(ss_fit), make_rng(ss_price)

    n_fit = n_paths // 2 if two_pass else n_paths
    t0 = time.perf_counter()
    fit_paths = model.sample_paths(S0, r, q, times, n_fit, rng_fit)
    coeffs, value_coeffs, in_sample_cf, conds, ex_frac = _fit_policy(
        fit_paths, times, payoff, r, order, basis
    )
    fit_time = time.perf_counter() - t0
    in_mean = float(in_sample_cf.mean())
    in_se = float(in_sample_cf.std(ddof=1) / math.sqrt(in_sample_cf.size))

    t1 = time.perf_counter()
    if two_pass:
        n_price = n_paths - n_fit
        price_paths = model.sample_paths(S0, r, q, times, n_price, rng_price)
        pay = _apply_policy(price_paths, times, payoff, r, coeffs, order,
                            basis, use_numba)
    else:
        pay = in_sample_cf
    price_time = time.perf_counter() - t1
    price = float(pay.mean())
    se = float(pay.std(ddof=1) / math.sqrt(pay.size))
    return {
        "price": price,
        "std_error": se,
        "coeffs": coeffs,
        "value_coeffs": value_coeffs,
        "times": times,
        "diagnostics": {
            "bias": "low (suboptimal-policy lower bound; see module docstring)",
            "two_pass": two_pass,
            "in_sample_price": in_mean,
            "in_sample_se": in_se,
            "order": order,
            "basis": basis,
            "n_fit_paths": n_fit,
            "n_price_paths": int(pay.size),
            "exercise_fraction_fit": ex_frac,
            "design_cond_mean": float(np.mean(conds)) if conds else float("nan"),
            "design_cond_max": float(np.max(conds)) if conds else float("nan"),
            "fit_time_sec": fit_time,
            "price_time_sec": price_time,
            "numba_used": bool(use_numba and _HAVE_NUMBA and basis == "laguerre"),
        },
    }


# --------------------------------------------------------------------------- #
# Andersen-Broadie dual upper bound
# --------------------------------------------------------------------------- #
# Andersen-Broadie dual upper bound
# --------------------------------------------------------------------------- #
def _policy_forward_value(S_start, j_start, times, payoff, r, q, sigma,
                          coeffs, order, basis, rng):
    """Follow the LSM policy from date ``j_start`` given states ``S_start``
    at t_{j_start}; one realization per state. Returns (policy_value,
    hold_to_expiry_value), both discounted to time 0 and computed ON THE
    SAME SUB-PATH -- the second is the control variate whose conditional
    mean is the analytic European price at the launch state.

    The policy consults the ITM-only regression exclusively where
    intrinsic > 0 -- inside its fitted region -- so no extrapolation
    pathology arises here (unlike naively evaluating the regression as a
    value function at arbitrary states)."""
    m = len(times) - 1
    N = S_start.size
    S = S_start.astype(float).copy()
    alive = np.ones(N, dtype=bool)
    pay = np.zeros(N)
    df = np.exp(-r * times)
    for j in range(j_start, m):
        beta = coeffs[j] if 1 <= j < m else None
        if beta is not None and alive.any():
            h = payoff.intrinsic(S)
            cand = alive & (h > 0.0)
            if cand.any():
                X = design_matrix(S[cand], payoff.strike, order, basis)
                ex = h[cand] > X @ beta
                idx = np.nonzero(cand)[0][ex]
                pay[idx] = h[idx] * df[j]
                alive[idx] = False
        dt = times[j + 1] - times[j]
        Z = rng.standard_normal(N)
        S = S * np.exp((r - q - 0.5 * sigma * sigma) * dt
                       + sigma * math.sqrt(dt) * Z)
    hT = payoff.intrinsic(S)
    pay[alive] = hT[alive] * df[m]
    return pay, hT * df[m]


def andersen_broadie_upper(
    model: GBM, S0: float, r: float, q: float, payoff,
    coeffs: list, times: np.ndarray,
    order: int = 3, basis: str = "laguerre",
    n_outer: int = 800, n_inner: int = 128, seed=None,
    method: str = "subsim", value_coeffs: list | None = None,
) -> tuple[float, float, dict]:
    """Duality-based upper bound from the LSM policy. Returns (upper, se, diag).

    For any martingale M with M_0 = 0:  V_0 <= E[max_k (h~_k - M_k)]
    (h~ = discounted payoff). The martingale is built from the LOWER-BOUND
    PROCESS L_k = value of following the LSM policy from date k:

        M_k = sum_{j<=k} ( l_j - e_{j-1} ),
        e_j = (1/n_inner) sum of sub-simulated policy values launched one
              step from the outer state S_j        [estimates E_j[L_{j+1}]]
        l_j = h~_j where the policy exercises at (j, S_j)  [exact, no noise]
            = e_j on continuation states                    [reuses e_j]
        l_m = h~_m.

    The e_j reuse telescopes (Glasserman ch.8 presentation of
    Andersen-Broadie 2004): consecutive increments cancel the shared e_j, so
    each sub-simulation batch is launched exactly once per (path, date).
    Sub-simulation noise is zero-mean given the outer filtration and, by
    Jensen, noise inside the max only INCREASES the expectation: the
    estimator stays a valid -- conservative -- upper bound, tightening as
    n_inner grows (Andersen-Broadie 2004, Prop. 4.1-type argument).

    method='subsim' (default): the construction above -- the real
    Andersen-Broadie estimator. Cost O(n_outer * n_inner * n_steps^2 / 2)
    path-steps.

    method='value': cheap one-step variant that replaces L by the
    regression readout v~_k(S) = e^{-r t_k} max(h(S), max(Chat_k(S), 0))
    using ``value_coeffs`` (the ALL-PATHS value regression from lsm_price --
    an ITM-only fit extrapolated OTM produces garbage increments). Its gap
    reflects the GLOBAL quality of a low-order polynomial value fit and is
    typically several times wider than subsim's; it is kept because the
    comparison is itself the diagnostic the spec asks for: a wide duality
    gap means the approximation architecture is too weak.
    """
    if not isinstance(model, GBM):
        raise InputValidationError("andersen_broadie_upper: GBM only (see LSM note)")
    rng = make_rng(seed)
    sigma = model.sigma
    times = np.asarray(times, dtype=float)
    m = len(times) - 1
    K = payoff.strike
    p_cols = order + 2
    for c in coeffs:
        if c is not None and c.size != p_cols:
            raise InputValidationError(
                f"coeffs were fitted with a different basis size ({c.size} "
                f"columns) than order={order} implies ({p_cols}); pass the "
                "same order/basis used in lsm_price."
            )

    outer = model.sample_paths(S0, r, q, times, n_outer, rng)
    h = payoff.intrinsic(outer)                      # (n_outer, m+1)
    df = np.exp(-r * times)
    h_disc = h * df[None, :]

    if method == "value":
        if value_coeffs is None:
            raise InputValidationError(
                "method='value' needs value_coeffs (lsm result['value_coeffs'])"
            )

        def chat(S_flat: np.ndarray, k: int) -> np.ndarray:
            if k >= m or value_coeffs[k] is None:
                return np.zeros_like(S_flat)
            X = design_matrix(S_flat, K, order, basis)
            return np.maximum(X @ value_coeffs[k], 0.0)

        M = np.zeros(n_outer)
        U = h_disc[:, 0].copy()
        for k in range(1, m + 1):
            dt = times[k] - times[k - 1]
            Zin = rng.standard_normal((n_outer, n_inner))
            S_in = outer[:, k - 1][:, None] * np.exp(
                (r - q - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Zin
            )
            flat = S_in.ravel()
            v_in = df[k] * np.maximum(payoff.intrinsic(flat), chat(flat, k))
            E_prev = v_in.reshape(n_outer, n_inner).mean(axis=1)
            v_out = df[k] * np.maximum(h[:, k], chat(outer[:, k], k))
            M += v_out - E_prev
            np.maximum(U, h_disc[:, k] - M, out=U)
    elif method == "subsim":
        # --- pilot pass: per-date control-variate coefficients ------------
        # Control: the hold-to-expiry payoff E~ on the SAME sub-path, whose
        # conditional mean at a launch state is the ANALYTIC European price.
        # beta = 1 is wrong here -- early exercise truncates the payoff
        # distribution, so Var(L~) < Var(E~) and unit beta over-corrects.
        # beta_j = Cov(L~, E~)/Var(E~) is estimated per date on a RESERVED
        # slice of outer paths whose sub-simulations are used for nothing
        # else, keeping the main estimator exactly unbiased (same
        # pilot-independence discipline as the European MC engine).
        n_pilot = int(np.clip(n_outer // 8, 32, 128))
        n_main = n_outer - n_pilot
        if n_main < 32:
            raise InputValidationError("n_outer too small for pilot + main split")
        betas = np.zeros(m)
        for j in range(m):
            dt = times[j + 1] - times[j]
            Zin = rng.standard_normal((n_pilot, n_inner))
            S1 = outer[:n_pilot, j][:, None] * np.exp(
                (r - q - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Zin
            )
            Lp, Ep = _policy_forward_value(S1.ravel(), j + 1, times, payoff,
                                           r, q, sigma, coeffs, order, basis, rng)
            var_e = float(Ep.var(ddof=1))
            betas[j] = (float(np.cov(Lp, Ep, ddof=1)[0, 1]) / var_e
                        if var_e > 1e-300 else 0.0)

        # --- main pass -----------------------------------------------------
        # e[:, j] = E-hat_j[L~_{j+1}] = mean_i(L~_i - beta_j E~_i)
        #           + beta_j * df_j * BS(S_j, T - t_j)
        main = outer[n_pilot:]
        h_m = h[n_pilot:]
        h_disc_m = h_disc[n_pilot:]
        e = np.empty((n_main, m))
        for j in range(m):
            dt = times[j + 1] - times[j]
            Zin = rng.standard_normal((n_main, n_inner))
            S1 = main[:, j][:, None] * np.exp(
                (r - q - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Zin
            )
            vals, euro = _policy_forward_value(S1.ravel(), j + 1, times, payoff,
                                               r, q, sigma, coeffs, order,
                                               basis, rng)
            resid = (vals - betas[j] * euro).reshape(n_main, n_inner).mean(axis=1)
            tau = times[m] - times[j]
            euro_mean = df[j] * np.asarray(
                bs_price(main[:, j], K, tau, r, q, sigma, payoff.option_type)
            )
            e[:, j] = resid + betas[j] * euro_mean

        # --- martingale + ITM-restricted max -------------------------------
        # The max may validly be restricted to dates where the payoff is in
        # the money (plus maturity): exercising OTM pays 0 <= continuation,
        # so the sup over stopping times restricted to
        # D = {k : h_k > 0} u {m} still equals V0, and for any D-valued tau,
        # h~_tau - M_tau <= max_{k in D}(h~_k - M_k) pathwise. Dropping OTM
        # dates removes their (pure-noise) exceedance terms from the max --
        # a strict tightening of the ESTIMATE at zero cost to validity.
        M = np.zeros(n_main)
        U = np.where(h_m[:, 0] > 0.0, h_disc_m[:, 0], -np.inf)
        for k in range(1, m + 1):
            if k == m:
                ell = h_disc_m[:, m]
            else:
                beta = coeffs[k]
                ex = np.zeros(n_main, dtype=bool)
                if beta is not None:
                    itm = h_m[:, k] > 0.0
                    if itm.any():
                        X = design_matrix(main[itm, k], K, order, basis)
                        ex[itm] = h_m[itm, k] > X @ beta
                ell = np.where(ex, h_disc_m[:, k], e[:, k])
            M += ell - e[:, k - 1]
            cand = h_disc_m[:, k] - M
            if k < m:
                cand = np.where(h_m[:, k] > 0.0, cand, -np.inf)
            np.maximum(U, cand, out=U)
        n_outer = n_main  # SE below uses the main rows only
    else:
        raise InputValidationError("method must be 'subsim' or 'value'")

    upper = float(U.mean())
    se = float(U.std(ddof=1) / math.sqrt(n_outer))
    diag = {
        "n_outer": n_outer,
        "n_inner": n_inner,
        "method": method,
        "note": ("valid upper bound in expectation; finite n_inner noise "
                 "only raises it (Jensen) -- conservative"),
    }
    return upper, se, diag
