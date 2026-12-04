"""Uncertainty: do placebo confidence intervals cover the true effect?

For each simulated test panel we form the 95% interval tau_hat +/- 1.96 se, where se is
the placebo standard error of Arkhangelsky et al. (2021, Alg. 4): every donor in turn is
treated as the target (the other donors serve as its donors) and se is the s.d. of those
placebo estimates. This is the inference procedure used for a single treated unit, and it
is the same for every method, so methods differ only in their point estimates.

Writes results_t1/coverage.json (config.RESULTS). Usage: python exp_coverage.py [n_panels_per_regime] [METHOD ...]
Naming methods re-runs only those and merges them into the existing results file.
"""
import json, os, sys, time
import numpy as np

from config import TEST_REGIMES, test_set, RESULTS
from methods import all_estimators, MAIN


def placebo_panels(y_pre, y_post):
    """[B, N, T] -> [B*N0, N0, T]: donor j as target, remaining donors as its donors."""
    B, N, _ = y_pre.shape
    n0 = N - 1
    idx = np.array([[j] + [k for k in range(1, N) if k != j] for j in range(1, N)])
    return (y_pre[:, idx].reshape(B * n0, n0, -1), y_post[:, idx].reshape(B * n0, n0, -1))


def main(n, only=()):
    est = all_estimators(neural_names=("Milestone (GRU-dist)", "Attn-SDID (mixed shapes)", MAIN))
    out = {}
    if only:
        est = {k: v for k, v in est.items() if k in only}
        prev = json.load(open(f"{RESULTS}/coverage.json"))
        assert prev["n_panels"] == n
        out = prev["results"]
    for regime in TEST_REGIMES:
        d = test_set(regime, n=n)
        y_pre, y_post, tau = d["y0_pre"], d["y0_post"].copy(), d["tau"]
        y_post[:, 0] += tau[:, None]                  # observed (treated) target outcomes
        p_pre, p_post = placebo_panels(y_pre, y_post)
        n0 = y_pre.shape[1] - 1
        res = out.get(regime, {})
        for name, f in est.items():
            t = time.time()
            tau_hat = (y_post[:, 0] - f(y_pre, y_post)).mean(axis=1)
            tau_p = (p_post[:, 0] - f(p_pre, p_post)).mean(axis=1).reshape(n, n0)
            se = tau_p.std(axis=1)
            err = tau_hat - tau
            res[name] = {
                "coverage": float((np.abs(err) <= 1.96 * se).mean()),
                "ci_length": float((2 * 1.96 * se).mean()),
                "att_rmse": float(np.sqrt((err ** 2).mean())),
                "mean_se": float(se.mean()),
                "seconds": time.time() - t,
            }
            print(f"{regime:10s} {name:24s} cover {res[name]['coverage']:.3f}  "
                  f"len {res[name]['ci_length']:.2f}  rmse {res[name]['att_rmse']:.3f}  "
                  f"({time.time() - t:.0f}s)", flush=True)
        out[regime] = res
    os.makedirs(RESULTS, exist_ok=True)
    json.dump({"n_panels": n, "results": out}, open(f"{RESULTS}/coverage.json", "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500, tuple(sys.argv[2:]))
