"""Speed: wall-clock time to produce estimates, single CPU thread.

SC and SDID solve a constrained least-squares problem per panel (batched FISTA,
3000 iterations); the neural model is one forward pass. We time
  (a) Prop 99-shaped panels (N0=38, T0=19, T1=12) at several batch sizes,
  (b) growing donor pools at a fixed batch of 50 panels, and
  (c) a full Prop 99-style analysis: one estimate plus 38 placebo re-fits.
Run with OMP_NUM_THREADS=1. Writes results_t1/speed.json (config.RESULTS). Usage: python exp_speed.py
"""
import glob, json, os, time
import numpy as np

from config import test_set, RESULTS
from methods import BASELINES, attn_predict, milestone_predict, load_runs, MAIN_PREFIX
from exp_coverage import placebo_panels


def timeit(f, a, b, reps):
    f(a[:1], b[:1])                       # warm-up
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        f(a, b)
        best = min(best, time.perf_counter() - t)
    return best


def main():
    est = {"SC": BASELINES["SC"], "SDID": BASELINES["SDID"], "ASCM": BASELINES["ASCM"],
           "SyncTwin": BASELINES["SyncTwin"],
           "Milestone (GRU-dist)": milestone_predict(load_runs("mu0")[:1]),
           "Attn-SDID": attn_predict(load_runs(MAIN_PREFIX)[:1])}
    out = {"batch": {}, "donors": {}, "prop99_analysis": {}}

    d = test_set("standard", n=1000)
    for bs in [1, 10, 100, 1000]:
        a, b = d["y0_pre"][:bs], d["y0_post"][:bs]
        out["batch"][bs] = {k: timeit(f, a, b, 3 if bs < 1000 else 1) / bs for k, f in est.items()}
        print("batch", bs, {k: f"{v * 1e3:.2f} ms" for k, v in out["batch"][bs].items()}, flush=True)

    for n0 in [10, 20, 38, 75, 150, 300]:
        d = test_set("standard", n=50, n_donors=n0)
        a, b = d["y0_pre"], d["y0_post"]
        out["donors"][n0] = {k: timeit(f, a, b, 2) / 50 for k, f in est.items()
                             if k != "Milestone (GRU-dist)"}
        print("donors", n0, {k: f"{v * 1e3:.2f} ms" for k, v in out["donors"][n0].items()}, flush=True)

    d = test_set("standard", n=1)
    pp, pq = placebo_panels(d["y0_pre"], d["y0_post"])
    for k, f in est.items():
        out["prop99_analysis"][k] = (timeit(f, d["y0_pre"], d["y0_post"], 3)
                                     + timeit(f, pp, pq, 3))
    print("one estimate + 38 placebos:",
          {k: f"{v:.3f} s" for k, v in out["prop99_analysis"].items()})

    secs = [json.load(open(p))["seconds"] for p in glob.glob(f"runs/{MAIN_PREFIX}_seed*.json")]
    out["train_seconds_per_seed"] = float(np.mean(secs))
    out["main_prefix"] = MAIN_PREFIX
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(f"{RESULTS}/speed.json", "w"), indent=1)


if __name__ == "__main__":
    main()
