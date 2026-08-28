from optpricer import (price, vanilla, MarketData, GBM,
                       BlackScholesEngine, LatticeEngine,
                       MonteCarloEngine, LongstaffSchwartzEngine)

opt = vanilla("call", strike=100, maturity=1.0)
mkt = MarketData(spot=100, rate=0.05, dividend_yield=0.02)

r = price(opt, mkt, BlackScholesEngine(GBM(sigma=0.20)))
r.price, r.greeks["delta"], r.greeks["vanna"]
print("BS call:", r.price, " delta:", r.greeks["delta"], " vanna:", r.greeks["vanna"])


am   = vanilla("put", 100, 1.0, "american")
mkt2 = MarketData(100, 0.10, 0.0)

tree = price(am, mkt2, LatticeEngine(GBM(0.20), "lr", steps=1001,
                                     return_boundary=True))
tree.price                                    # 4.8159
tree.diagnostics["exercise_boundary"]         # (times, S*) arrays
print("Tree American put:", tree.price)


lsm = price(am, mkt2, LongstaffSchwartzEngine(
    GBM(0.20), n_paths=200_000, n_steps=50, seed=42,
    dual=True, n_outer=600, n_inner=512))
lsm.price                                     # LSM lower bound
lsm.diagnostics["upper_bound"]                # Andersen-Broadie dual
lsm.diagnostics["duality_gap"]                # small = basis is adequate
print("LSM lower:", lsm.price)
print("AB upper:", lsm.diagnostics["upper_bound"], " gap:", lsm.diagnostics["duality_gap"])

qmc = price(opt, mkt, MonteCarloEngine(GBM(0.20), n_paths=2**16,
                                       qmc=True, qmc_replicates=16, seed=1))
qmc.price, qmc.std_error                      # SE from randomized replicates
print("QMC:", qmc.price, "+-", qmc.std_error)