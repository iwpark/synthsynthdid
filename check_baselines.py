"""Sanity checks: FISTA simplex solver vs. SLSQP, and quick baseline metrics."""
import time
import numpy as np
from scipy.optimize import minimize
from sim import REGIMES, simulate
from baselines import simplex_least_squares, did, synthetic_control, sdid, metrics

d = simulate(REGIMES["standard"], 8, seed=0)
yp = d["y0_pre"]
A = np.swapaxes(yp[:, 1:], 1, 2); A = A - A.mean(axis=1, keepdims=True)
b = yp[:, 0] - yp[:, 0].mean(axis=1, keepdims=True)
ridge = 0.3
x = simplex_least_squares(A, b, ridge=ridge, iters=3000)
worst = 0.0
for i in range(8):
    f = lambda w: ((A[i] @ w - b[i]) ** 2).mean() + ridge * (w ** 2).sum()
    res = minimize(f, np.full(38, 1 / 38), method="SLSQP", bounds=[(0, 1)] * 38,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"maxiter": 2000, "ftol": 1e-14})
    worst = max(worst, f(x[i]) - res.fun, np.abs(x[i] - res.x).max())
print("ridge problem: max(obj gap, weight gap) vs SLSQP =", worst)
# unpenalised (SC) problem: compare objective values only (minimiser not unique)
A2 = np.swapaxes(yp[:, 1:], 1, 2); b2 = yp[:, 0]
x2 = simplex_least_squares(A2, b2, iters=3000)
gap = 0.0
for i in range(8):
    f = lambda w: ((A2[i] @ w - b2[i]) ** 2).mean()
    res = minimize(f, np.full(38, 1 / 38), method="SLSQP", bounds=[(0, 1)] * 38,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"maxiter": 2000, "ftol": 1e-14})
    gap = max(gap, f(x2[i]) - res.fun)
print("SC problem: max objective gap vs SLSQP =", gap)

for name in ["standard", "high_noise", "nonlinear"]:
    d = simulate(REGIMES[name], 1000, seed=1)
    t = time.time()
    y = d["y0_post"][:, 0]
    out = {"DiD": did(d["y0_pre"], d["y0_post"]),
           "SC": synthetic_control(d["y0_pre"], d["y0_post"])[0],
           "SDID": sdid(d["y0_pre"], d["y0_post"])[0]}
    print(name, round(time.time() - t, 1), "s")
    for k, v in out.items():
        m = metrics(v, y)
        print(f"  {k:5s} att_rmse={m['att_rmse']:.3f} bias={m['att_bias']:+.3f} path_rmse={m['path_rmse']:.3f}")
