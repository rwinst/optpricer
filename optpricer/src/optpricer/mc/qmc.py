"""Quasi-Monte Carlo machinery (Part 3): scrambled Sobol + Brownian bridge.

Why QMC at all: pseudo-random MC error decays as N^{-1/2} no matter what.
Low-discrepancy (Sobol) points fill the unit cube far more evenly, and for
integrands of LOW EFFECTIVE DIMENSION the error decays close to N^{-1}
(Koksma-Hlawka: error <= V(f) * D*_N, with star-discrepancy D*_N ~
(log N)^d / N).

Why *scrambled* Sobol (Owen): a raw Sobol sequence is deterministic -- it
gives you one number and NO error bar, and its unrandomized projections
have structure that can bite. Owen scrambling randomizes each digit
permutation while preserving the low-discrepancy (in fact it can improve
the rate to N^{-3/2} for smooth integrands). Crucially it makes each
replicate an UNBIASED estimator, so R independent scrambles give a
legitimate standard error: mean of replicate means +/- std/sqrt(R). QMC
prices in this library always come from randomized replicates -- a QMC
price without an error bar would violate the library's own MC contract.

Why the Brownian bridge: Sobol coordinates are not created equal -- the
first dimensions are the most uniform. The standard (incremental) path
construction spreads the terminal value's variance evenly across all d
dimensions, so a 250-step path is a genuinely 250-dimensional integral and
QMC's edge fades. The bridge instead spends dimension 1 on W(T) (which
alone carries most of the payoff variance for typical contracts),
dimension 2 on the midpoint, and so on -- pushing the variance into the
leading coordinates and shrinking the EFFECTIVE dimension while leaving
the joint law of the path EXACTLY unchanged. The construction is a linear
map of iid normals with the same covariance, which is also what makes it
unit-testable deterministically: the map on normalized increments must be
an orthogonal matrix (B B^T = I), asserted exactly in the test suite.

scipy.stats.qmc.Sobol(scramble=True) implements Owen-style scrambling
(LMS + digital shift). Sobol balance requires N = 2^m points; the engine
rounds the request up and reports the actual count.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from ..types import InputValidationError

__all__ = [
    "sobol_normals",
    "BrownianBridge",
]

_CLIP = 1e-15


def sobol_normals(n_points: int, dim: int, seed) -> np.ndarray:
    """(2^ceil(log2 n_points), dim) standard normals from scrambled Sobol.

    Inverse-CDF (ndtri) mapping preserves the low-discrepancy structure
    coordinate-wise (it is monotone), unlike Box-Muller which scrambles
    pairs of coordinates together.
    """
    if dim < 1:
        raise InputValidationError("dim must be >= 1")
    m = max(int(math.ceil(math.log2(max(n_points, 2)))), 1)
    rng = np.random.Generator(np.random.PCG64(seed))  # accepts int/SeedSequence/None
    eng = qmc.Sobol(d=dim, scramble=True, seed=rng)
    u = eng.random_base2(m)
    return ndtri(np.clip(u, _CLIP, 1.0 - _CLIP))


class BrownianBridge:
    """Brownian-bridge construction on a fixed time grid (Jaeckel's algorithm,
    arbitrary number of steps -- powers of two not required).

    Precomputes, for each construction stage i:
      * bridge_index[i]: which time index is fixed at this stage,
      * left/right anchors and interpolation weights,
      * the conditional standard deviation multiplying Z[:, i].

    Stage 0 fixes W(T) = sqrt(T) * Z[:, 0]; stage i then fixes the midpoint
    of the widest remaining gap by the Brownian-bridge conditional law
        W(t_m) | W(t_l), W(t_r) ~ N( ((t_r-t_m) W_l + (t_m-t_l) W_r)/(t_r-t_l),
                                     (t_m-t_l)(t_r-t_m)/(t_r-t_l) ).
    """

    def __init__(self, times: np.ndarray):
        times = np.asarray(times, dtype=float)
        if times[0] != 0.0:
            raise InputValidationError("times must start at 0")
        t = times[1:]
        n = t.size
        if n < 1 or np.any(np.diff(times) <= 0):
            raise InputValidationError("times must be strictly increasing, >=1 step")
        self.t = t
        self.n = n
        bridge_index = np.zeros(n, dtype=int)
        left_index = np.zeros(n, dtype=int)
        right_index = np.zeros(n, dtype=int)
        left_w = np.zeros(n)
        right_w = np.zeros(n)
        stddev = np.zeros(n)
        is_set = np.zeros(n, dtype=bool)

        bridge_index[0] = n - 1
        stddev[0] = math.sqrt(t[n - 1])
        left_index[0] = -1
        right_index[0] = -1
        is_set[n - 1] = True

        j = 0
        for i in range(1, n):
            while is_set[j]:
                j += 1
            k = j
            while not is_set[k]:
                k += 1
            m = j + (k - 1 - j) // 2
            bridge_index[i] = m
            li = j - 1  # -1 encodes the t=0 anchor, W(0) = 0
            left_index[i] = li
            right_index[i] = k
            tl = t[li] if li >= 0 else 0.0
            tr, tm = t[k], t[m]
            left_w[i] = (tr - tm) / (tr - tl)
            right_w[i] = (tm - tl) / (tr - tl)
            stddev[i] = math.sqrt((tm - tl) * (tr - tm) / (tr - tl))
            is_set[m] = True
            j = k + 1
            if j >= n:
                j = 0
        self.bridge_index = bridge_index
        self.left_index = left_index
        self.right_index = right_index
        self.left_w = left_w
        self.right_w = right_w
        self.stddev = stddev

    # ------------------------------------------------------------------ #
    def path_values(self, Z: np.ndarray) -> np.ndarray:
        """Map iid N(0,1) draws Z (n_paths, n) to W(t_1..t_n) (n_paths, n)."""
        if Z.shape[1] != self.n:
            raise InputValidationError(
                f"Z has {Z.shape[1]} columns, bridge expects {self.n}"
            )
        W = np.empty_like(Z, dtype=float)
        W[:, self.bridge_index[0]] = self.stddev[0] * Z[:, 0]
        for i in range(1, self.n):
            li = self.left_index[i]
            Wl = W[:, li] if li >= 0 else 0.0
            W[:, self.bridge_index[i]] = (
                self.left_w[i] * Wl
                + self.right_w[i] * W[:, self.right_index[i]]
                + self.stddev[i] * Z[:, i]
            )
        return W

    def increments_as_normals(self, Z: np.ndarray) -> np.ndarray:
        """Map iid N(0,1) Z to per-step standardized increments
        (W(t_k) - W(t_{k-1})) / sqrt(dt_k) -- ready to feed a GBM/exact
        scheme's ``Z`` argument. Distribution-preserving: output is again
        iid N(0,1) (the composite map is orthogonal)."""
        W = self.path_values(Z)
        dW = np.diff(np.concatenate([np.zeros((Z.shape[0], 1)), W], axis=1), axis=1)
        dts = np.diff(np.concatenate([[0.0], self.t]))
        return dW / np.sqrt(dts)[None, :]

    def transform_matrix(self) -> np.ndarray:
        """The linear map B with increments_as_normals(Z) = Z @ B.T.

        Because the bridge preserves the iid-normal law of standardized
        increments, B must be ORTHOGONAL: B @ B.T == I exactly (up to
        floating point). The test suite asserts this deterministically --
        no sampling involved."""
        return self.increments_as_normals(np.eye(self.n)).T
