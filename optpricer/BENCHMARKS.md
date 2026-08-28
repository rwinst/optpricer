# optpricer benchmarks

Machine: x86_64, **single vCPU sandbox** -- wall times below are one-core numbers, and `n_jobs > 1` cannot help on this box (the chunked joblib path is exercised for correctness in the tests, not for speed here). Python 3.12.3, numpy 2.4.4.

## European call (S=100, K=100, T=1, r=5%, q=2%, sigma=20%)

Closed form (reference): **9.227006**

| engine | price | error / SE | time (s) |
|---|---:|---:|---:|
| Black-Scholes closed form | 9.227006 | err 0.00e+00 | 0.000 |
| CRR binomial, N=1000 | 9.225062 | err 1.94e-03 | 0.015 |
| Leisen-Reimer, N=1001 | 9.227005 | err 3.76e-07 | 0.014 |
| Boyle trinomial, N=1000 | 9.226034 | err 9.72e-04 | 0.017 |
| CRR + Richardson (500, 1000) | 9.227005 | err 4.88e-07 | 0.020 |
| MC plain, 200k paths | 9.145910 | SE 3.07e-02 | 0.013 |
| MC antithetic | 9.208039 | SE 2.30e-02 | 0.008 |
| MC + terminal-stock CV | 9.215116 | SE 1.34e-02 | 0.011 |
| MC antithetic + CV | 9.224782 | SE 6.66e-03 | 0.009 |
| QMC (Sobol+Owen, 16 x 2^16) | 9.227054 | SE 3.73e-05 | 0.052 |

All MC rows share seed 1. Note the plain-MC draw happens to land about 2.6 SE below truth -- inside a 99% interval, and exactly what a standard error is for: the SE column, not the price column, is the accuracy claim. The coverage test in the suite verifies those claims over 100 independent seeds.

## Variance reduction at equal path count (200k, same seed)

| method | SE | reduction vs plain | note |
|---|---:|---:|---|
| plain | 3.09e-02 | 1.0x | |
| antithetic | 2.31e-02 | 2x (variance) | monotone payoff: odd part cancels |
| terminal-stock CV | 1.34e-02 | 5x (variance) | beta from independent pilot |
| European CV | 0.00e+00 | exact (control = payoff) | control IS the answer here, hence the silly factor -- the honest use is Asian-vs-geometric below |
| antithetic + CV | 6.73e-03 | 21x (variance) | composable |
| arithmetic Asian + geometric CV | 6.83e-04 | 1403x (variance) | plain SE was 2.42e-02; closed-form control mean |

**When antithetic does nothing:** the symmetric payoff |S_T - F| has almost no odd-in-Z component; SE goes 3.85e-02 -> 5.30e-02 (0.73x) -- pay the complexity only for monotone payoffs.

## Importance sampling: deep out-of-the-money (K=200, T=0.25)

True price: 6.929e-12 (about a 10-sigma move).

| estimator | price | SE | rel. SE |
|---|---:|---:|---:|
| plain, 200k paths | 0.000e+00 | 0.0e+00 | - |
| exponentially tilted (auto drift) | 6.903e-12 | 3.0e-14 | 0.4% |

Plain MC sees essentially zero payoffs; the tilt centers paths on the strike and recovers the price within 0.9 SE of truth.

## American put benchmark (S=K=100, r=10%, q=0, sigma=20%, T=1)

Tree reference (Leisen-Reimer, N=2001): **4.81588** (0.05s).

LSM (200k paths, 50 dates, weighted-Laguerre order 3, two-pass): lower bound **4.79774 +- 0.01829** (1.5s; in-sample 4.80884).

Design conditioning, mean/max over dates: weighted Laguerre 2.0e+08 / 5.4e+09; the same regression on raw monomials in S: 9.7e+12 / 2.7e+14 -- five to six orders worse. SVD least squares survives it; a normal-equations solver would not.

### Andersen-Broadie dual (sub-simulation, pilot-beta European CV, ITM-restricted max)

| n_inner | upper bound | SE | duality gap | time (s) |
|---:|---:|---:|---:|---:|
| 128 | 5.03826 | 0.02632 | 0.24052 | 3.5 |
| 256 | 4.91813 | 0.01649 | 0.12039 | 7.2 |
| 512 | 4.86114 | 0.01051 | 0.06340 | 14.8 |

The gap fits **a + b/n_inner** with a = 0.0033, b = 30.3: the measured gap at these budgets is almost entirely the documented conservative Jensen bias of nested noise inside the max, and the extrapolated intrinsic gap of the order-3 policy is ~0.003 -- the regression basis is genuinely adequate here. A wide gap that does NOT shrink like 1/n_inner is the tell for a weak basis.

**Bracket check:** [4.7429, 4.8927] contains the tree value 4.81588. (Lower side prices the 50-date Bermudan, worth slightly less than the continuous American by construction.)

### Numba forward pass (honest report)

Prices agree to the last bit (4.7977375198 vs 4.7977375198). Forward-pass time: numpy 0.38s; numba first call 0.38s (includes JIT), cached call 0.19s. The fit is LAPACK-bound either way, so end-to-end the gain is modest: 1.5s -> 1.3s. Numba earns its keep on much larger path counts or per-path logic that resists vectorization -- reported, not oversold.

## Model cross-validation (one line each; the tests do this in anger)

* Heston: characteristic function 9.2425 vs QE Monte Carlo 9.2405 +- 0.0366 (0.1 SE apart).
* Merton: series 12.7355 (12 terms, tail bound 1.5e-11) vs exact-jump MC 12.7408 +- 0.0498.
