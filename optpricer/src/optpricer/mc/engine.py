"""European Monte Carlo engine (Part 3).

Every price returns (price, standard_error, confidence_interval) inside a
PriceResult -- never a bare float.

Variance-reduction techniques are independently toggleable AND composable.
The composition works because each technique is expressed as a transform on
per-path (value, control) pairs:

1. **Importance sampling** multiplies the discounted payoff by the
   likelihood ratio FIRST:  Y_eff = w * Y  (and X_eff = w * X for any
   control -- E_Q[w X] = E_P[X], so the control's known mean is unchanged).
2. **Antithetic** averages mirrored pairs SECOND: the iid statistical unit
   becomes the pair mean (of Y_eff and X_eff alike). Computing the standard
   error over raw paths instead of pairs would overstate the sample size by
   2x -- a classic bug this engine cannot commit by construction.
3. **Control variates** act LAST on the iid units:
   Y_cv = Y - beta (X - E[X]) with beta estimated on an INDEPENDENT PILOT.

   The pilot matters: the variance-optimal beta* = Cov(Y,X)/Var(X), but
   plugging in the beta-hat estimated **on the same paths used for the
   final average** makes beta-hat correlated with those very samples --
   E[Ybar - beta_hat(Xbar - EX)] != E[Y], an O(1/n) bias that silently
   contaminates the error bar (the estimator is no longer a mean of iid
   terms). Estimating beta on a throwaway pilot slice and averaging on the
   remainder keeps the final estimator exactly linear in fresh iid samples:
   unbiased, with an honest SE. (The pilot costs a slice of paths; the
   variance reduction usually repays it many times over.)

Where each technique helps -- and hurts (Part 3 requires saying so):

* Antithetic pairs (Z, -Z): variance of a pair mean is
  (Var[f] + Cov[f(Z), f(-Z)]) / 2. It WINS when the payoff is monotone in Z
  (Cov < 0, e.g. calls/puts), does nothing at Cov = 0, and for payoffs with
  even symmetry f(Z) ~ f(-Z) (straddles, symmetric digitals around the
  forward) Cov > 0: you burn half your draws on copies -- strictly WORSE
  than plain MC at equal cost. Demonstrated in studies/convergence_study.py.
* Control variates: need |corr(Y, X)| meaningfully large; variance shrinks
  by (1 - corr^2). A weak control just wastes the pilot.
* Importance sampling (drift shift): for deep-OTM payoffs almost no plain
  path lands in the money -- the estimator is a rare-event lottery. Shifting
  the simulation drift so paths END NEAR THE STRIKE and reweighting by the
  exact likelihood ratio
      w = exp(-sum_i c_i Z_i + 1/2 sum_i c_i^2),   c_i = c sqrt(dt_i / T),
  (Z_i the SHIFTED draws) keeps the estimator unbiased while making hits
  common. The 'auto' shift solves E[ln S_T] = ln K:
      c = (ln(K/S0) - (r - q - sigma^2/2) T) / (sigma sqrt(T)).
  A WRONG shift (or a far-ITM target) fattens the weight tails and
  *increases* variance -- IS is a scalpel, not a default.

QMC (scrambled Sobol + Brownian bridge) lives on a separate branch: the
error bar comes from R independent Owen scramblings (mean of replicate
means +/- std/sqrt(R)), NOT from a per-path CLT -- Sobol points within one
replicate are deliberately not independent, so a per-path SE would be
meaningless. QMC excludes antithetic/IS by design (scrambling already
randomizes; mirroring Sobol points destroys their net structure). It does
NOT universally beat MC: the dimension study shows the advantage fading as
effective dimension grows -- see studies/convergence_study.py.

Parallelism: the outer loop splits paths into chunks driven by
SeedSequence.spawn children (provably independent streams) executed via
joblib. Results are bit-identical for a fixed (seed, n_chunks) regardless
of scheduling, because each chunk owns its stream.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.special import ndtri

from ..analytic.black_scholes import bs_price
from ..analytic.exotics import geometric_asian_price
from ..models import GBM, Heston, Merton
from ..payoffs import AsianPayoff
from ..types import (
    ExerciseStyle,
    InputValidationError,
    MarketData,
    OptionSpec,
    OptionType,
    PriceResult,
)
from .qmc import BrownianBridge, sobol_normals

__all__ = ["MonteCarloEngine"]

_CONTROLS = (None, "terminal_stock", "european", "geometric_asian")


def _stats(values: np.ndarray, ci_level: float) -> tuple[float, float, tuple[float, float]]:
    n = values.size
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(n)) if n > 1 else float("inf")
    z = float(ndtri(0.5 + ci_level / 2.0))
    return mean, se, (mean - z * se, mean + z * se)


@dataclass
class MonteCarloEngine:
    """European Monte Carlo pricing for GBM / Heston / Merton processes.

    Parameters
    ----------
    model : GBM | Heston | Merton
    n_paths : total simulated paths (QMC: points per replicate, rounded up
        to a power of two as Sobol balance requires).
    n_steps : time steps (path-dependent payoffs read this as their
        monitoring grid; 1 step suffices for terminal payoffs under the
        exact GBM/Merton schemes).
    antithetic / control_variate / importance_sampling : composable
        variance reduction, see module docstring. ``importance_sampling``
        accepts False, True ('auto' drift toward the strike) or an explicit
        float shift c. GBM only (Heston/Merton would need their own measure
        changes).
    qmc / qmc_replicates / brownian_bridge : randomized-QMC branch (GBM
        only; excludes antithetic and importance sampling).
    n_jobs : joblib workers for the outer chunk loop.
    """

    model: GBM | Heston | Merton
    n_paths: int = 100_000
    n_steps: int = 1
    seed: int | None = None
    antithetic: bool = False
    control_variate: str | None = None
    pilot_fraction: float = 0.10
    importance_sampling: bool | float = False
    qmc: bool = False
    qmc_replicates: int = 16
    brownian_bridge: bool = True
    n_jobs: int = 1
    ci_level: float = 0.95
    heston_martingale_correction: bool = True
    name: str = field(default="MonteCarloEngine", repr=False)

    # ------------------------------------------------------------------ #
    def _validate(self, option: OptionSpec) -> None:
        if option.exercise is ExerciseStyle.AMERICAN:
            raise InputValidationError(
                "MonteCarloEngine prices EUROPEAN exercise only. American "
                "options by simulation need an exercise policy: use "
                "LongstaffSchwartzEngine (LSM lower bound + Andersen-Broadie "
                "dual upper bound)."
            )
        if self.control_variate not in _CONTROLS:
            raise InputValidationError(
                f"control_variate must be one of {_CONTROLS}, got "
                f"{self.control_variate!r}"
            )
        if self.n_paths < 100:
            raise InputValidationError("n_paths < 100 cannot give a meaningful SE")
        if self.n_steps < 1:
            raise InputValidationError("n_steps must be >= 1")
        is_gbm = isinstance(self.model, GBM)
        uses_is = self.importance_sampling is not False
        if self.qmc:
            if not is_gbm:
                raise InputValidationError(
                    "QMC branch implemented for GBM (Brownian-driven, "
                    "inverse-CDF-mapped). Heston-QE's branchy uniform "
                    "transforms and Merton's Poisson draws break the smooth "
                    "point-to-path map QMC relies on."
                )
            if self.antithetic or uses_is:
                raise InputValidationError(
                    "qmc=True excludes antithetic and importance_sampling: "
                    "Owen scrambling already randomizes the point set, and "
                    "mirroring/shifting Sobol points destroys their net "
                    "structure. Compose CV with QMC instead."
                )
        if not is_gbm:
            if self.antithetic:
                raise InputValidationError(
                    "antithetic implemented for GBM only: mirroring normals "
                    "through Heston-QE's regime-switching uniform transform "
                    "or Merton's Poisson counts has no antithetic meaning."
                )
            if uses_is:
                raise InputValidationError("importance_sampling is GBM-only.")
            if self.control_variate in ("european", "geometric_asian"):
                raise InputValidationError(
                    f"control_variate={self.control_variate!r} needs the GBM "
                    "closed form for E[X]; under Heston/Merton use "
                    "'terminal_stock' (E[e^{-rT} S_T] = S0 e^{-qT} holds for "
                    "any risk-neutral model)."
                )
        # (geometric_asian control's payoff-type check happens in price(),
        #  where the payoff object is in hand.)

    # ------------------------------------------------------------------ #
    def price(self, option: OptionSpec, market: MarketData) -> PriceResult:
        t0 = time.perf_counter()
        self._validate(option)
        payoff = option.payoff
        if self.control_variate == "geometric_asian":
            if not (isinstance(payoff, AsianPayoff) and payoff.averaging == "arithmetic"):
                raise InputValidationError(
                    "'geometric_asian' control is meant for ARITHMETIC Asian "
                    "payoffs (same monitoring grid); got "
                    f"{type(payoff).__name__}."
                )
        if self.control_variate == "european" and not (
            hasattr(payoff, "strike") and hasattr(payoff, "option_type")
        ):
            raise InputValidationError(
                "'european' control needs a payoff exposing strike/option_type."
            )
        T = option.maturity
        times = np.linspace(0.0, T, self.n_steps + 1)
        if self.qmc:
            result = self._price_qmc(option, market, times)
        else:
            result = self._price_pseudo(option, market, times)
        result.diagnostics["time_sec"] = time.perf_counter() - t0
        result.diagnostics["model"] = type(self.model).__name__
        return result

    # ------------------------------------------------------------------ #
    # pseudo-random branch
    # ------------------------------------------------------------------ #
    def _price_pseudo(self, option, market, times) -> PriceResult:
        n_units_target = self.n_paths // 2 if self.antithetic else self.n_paths
        n_units_target = max(n_units_target, 2)
        n_chunks = max(int(self.n_jobs), 1)
        children = np.random.SeedSequence(self.seed).spawn(n_chunks)
        sizes = np.full(n_chunks, n_units_target // n_chunks)
        sizes[: n_units_target % n_chunks] += 1

        if n_chunks == 1:
            parts = [self._simulate_units(children[0], int(sizes[0]), option,
                                          market, times)]
        else:
            from joblib import Parallel, delayed

            parts = Parallel(n_jobs=n_chunks)(
                delayed(self._simulate_units)(c, int(s), option, market, times)
                for c, s in zip(children, sizes)
            )
        Y = np.concatenate([p[0] for p in parts])
        X = (np.concatenate([p[1] for p in parts])
             if parts[0][1] is not None else None)
        EX = parts[0][2]

        diagnostics: dict = {
            "n_paths": int(Y.size * (2 if self.antithetic else 1)),
            "n_units": int(Y.size),
            "n_steps": self.n_steps,
            "antithetic": self.antithetic,
            "importance_sampling": self.importance_sampling,
            "control_variate": self.control_variate,
            "n_jobs": n_chunks,
            "seed": self.seed,
        }
        if X is not None:
            Y, cv_diag = self._apply_control(Y, X, EX)
            diagnostics.update(cv_diag)
        mean, se, ci = _stats(Y, self.ci_level)
        return PriceResult(price=mean, std_error=se, ci=ci,
                           ci_level=self.ci_level, diagnostics=diagnostics,
                           engine=self.name)

    # ------------------------------------------------------------------ #
    def _simulate_units(self, seed_seq, n_units, option, market, times):
        """One chunk: simulate, weight (IS), pay off, pair (antithetic).

        Returns (Y_units, X_units | None, EX)."""
        rng = np.random.Generator(np.random.PCG64(seed_seq))
        payoff = option.payoff
        T = option.maturity
        S0, r, q = market.spot, market.rate, market.dividend_yield
        disc = math.exp(-r * T)
        m = len(times) - 1

        if isinstance(self.model, GBM):
            xi = rng.standard_normal((n_units, m))
            Z = np.vstack([xi, -xi]) if self.antithetic else xi
            w = 1.0
            if self.importance_sampling is not False:
                c = self._is_shift(option, market, T)
                dts = np.diff(times)
                c_vec = c * np.sqrt(dts / T)
                Z = Z + c_vec[None, :]
                w = np.exp(-(Z @ c_vec) + 0.5 * c * c)
            paths = self.model.sample_paths(S0, r, q, times, Z.shape[0], rng, Z=Z)
        elif isinstance(self.model, Heston):
            paths = self.model.sample_paths(
                S0, r, q, times, n_units, rng,
                martingale_correction=self.heston_martingale_correction,
            )
            w = 1.0
        else:  # Merton
            paths = self.model.sample_paths(S0, r, q, times, n_units, rng)
            w = 1.0

        Y = w * disc * payoff.value(paths, times)
        X = None
        EX = None
        if self.control_variate is not None:
            X_raw, EX = self._control_values(paths, times, option, market)
            X = w * X_raw
        if self.antithetic:
            h = Y.size // 2
            Y = 0.5 * (Y[:h] + Y[h:])
            if X is not None:
                X = 0.5 * (X[:h] + X[h:])
        return Y, X, EX

    # ------------------------------------------------------------------ #
    def _is_shift(self, option, market, T) -> float:
        if isinstance(self.importance_sampling, (int, float)) and \
                self.importance_sampling is not True:
            return float(self.importance_sampling)
        payoff = option.payoff
        if not hasattr(payoff, "strike"):
            raise InputValidationError(
                "importance_sampling='auto' needs a payoff with a strike to "
                "aim at; pass an explicit float shift instead."
            )
        S0, r, q = market.spot, market.rate, market.dividend_yield
        sig = self.model.sigma
        return (math.log(payoff.strike / S0) - (r - q - 0.5 * sig * sig) * T) / (
            sig * math.sqrt(T)
        )

    # ------------------------------------------------------------------ #
    def _control_values(self, paths, times, option, market):
        """(X_discounted, E[X]) for the configured control variate."""
        payoff = option.payoff
        T = option.maturity
        S0, r, q = market.spot, market.rate, market.dividend_yield
        disc = math.exp(-r * T)
        kind = self.control_variate
        if kind == "terminal_stock":
            # e^{-rT} S_T is a martingale-discounted asset: mean S0 e^{-qT}
            # under ANY risk-neutral model -- the one model-free control.
            return disc * paths[:, -1], S0 * math.exp(-q * T)
        if kind == "european":
            sgn = 1.0 if payoff.option_type is OptionType.CALL else -1.0
            X = disc * np.maximum(sgn * (paths[:, -1] - payoff.strike), 0.0)
            EX = float(bs_price(S0, payoff.strike, T, r, q, self.model.sigma,
                                payoff.option_type))
            return X, EX
        # geometric_asian
        geo = AsianPayoff(payoff.option_type, payoff.strike, averaging="geometric")
        X = disc * geo.value(paths, times)
        EX = geometric_asian_price(S0, payoff.strike, T, r, q, self.model.sigma,
                                   n_monitors=len(times) - 1,
                                   option_type=payoff.option_type)
        return X, EX

    # ------------------------------------------------------------------ #
    def _apply_control(self, Y, X, EX):
        """Pilot-estimated beta, applied to the independent remainder."""
        n = Y.size
        n_pilot = int(np.clip(int(self.pilot_fraction * n), 500, n // 2))
        Yp, Xp = Y[:n_pilot], X[:n_pilot]
        var_x = float(Xp.var(ddof=1))
        diag = {"cv_pilot_n": n_pilot}
        if var_x < 1e-300:
            diag["cv_beta"] = 0.0
            diag["cv_note"] = "control degenerate on pilot; CV skipped"
            return Y[n_pilot:], diag
        beta = float(np.cov(Yp, Xp, ddof=1)[0, 1] / var_x)
        Ym, Xm = Y[n_pilot:], X[n_pilot:]
        Ycv = Ym - beta * (Xm - EX)
        var_before = float(Ym.var(ddof=1))
        var_after = float(Ycv.var(ddof=1))
        diag.update(
            cv_beta=beta,
            cv_corr_pilot=float(np.corrcoef(Yp, Xp)[0, 1]),
            cv_variance_reduction_factor=(var_before / var_after
                                          if var_after > 0 else float("inf")),
        )
        return Ycv, diag

    # ------------------------------------------------------------------ #
    # randomized-QMC branch
    # ------------------------------------------------------------------ #
    def _price_qmc(self, option, market, times) -> PriceResult:
        payoff = option.payoff
        T = option.maturity
        S0, r, q = market.spot, market.rate, market.dividend_yield
        disc = math.exp(-r * T)
        m = len(times) - 1
        R = max(int(self.qmc_replicates), 2)
        root = np.random.SeedSequence(self.seed)
        children = root.spawn(R + 1)

        # beta for an optional control variate from an independent pseudo pilot
        beta = 0.0
        EX = None
        cv_diag = {}
        if self.control_variate is not None:
            rng = np.random.Generator(np.random.PCG64(children[-1]))
            Zp = rng.standard_normal((4096, m))
            pp = self.model.sample_paths(S0, r, q, times, 4096, rng, Z=Zp)
            Yp = disc * payoff.value(pp, times)
            Xp, EX = self._control_values(pp, times, option, market)
            vx = float(Xp.var(ddof=1))
            beta = float(np.cov(Yp, Xp, ddof=1)[0, 1] / vx) if vx > 0 else 0.0
            cv_diag = {"cv_beta": beta, "cv_pilot_n": 4096,
                       "cv_pilot": "independent pseudo-MC run"}

        bridge = BrownianBridge(times) if (self.brownian_bridge and m > 1) else None
        rep_means = np.empty(R)
        n_actual = None
        for i in range(R):
            Z = sobol_normals(self.n_paths, m, seed=children[i])
            n_actual = Z.shape[0]
            if bridge is not None:
                Z = bridge.increments_as_normals(Z)
            paths = self.model.sample_paths(S0, r, q, times, n_actual, None, Z=Z)
            y = disc * payoff.value(paths, times)
            if self.control_variate is not None:
                x, _ = self._control_values(paths, times, option, market)
                y = y - beta * (x - EX)
            rep_means[i] = y.mean()

        mean, se, ci = _stats(rep_means, self.ci_level)
        diagnostics = {
            "qmc": True,
            "replicates": R,
            "points_per_replicate": int(n_actual),
            "n_paths_total": int(n_actual * R),
            "brownian_bridge": bridge is not None,
            "n_steps": self.n_steps,
            "seed": self.seed,
            "se_definition": "std of replicate means / sqrt(R) "
                             "(randomized-QMC error bar)",
            **cv_diag,
        }
        return PriceResult(price=mean, std_error=se, ci=ci,
                           ci_level=self.ci_level, diagnostics=diagnostics,
                           engine=self.name + "[QMC]")
