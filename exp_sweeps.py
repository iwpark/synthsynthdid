"""Robustness sweeps (appendix): change one simulation setting at a time.

Starting from the `standard` regime we vary the noise level, the strength of selection
on trends, the pre-period length T0, and the donor-pool size N0. Neural models are the
ones trained on `standard`; the milestone model only runs at T0 = 19.
Writes results_t1/sweeps.json (config.RESULTS). Usage: python exp_sweeps.py [n_panels] [METHOD ...]
Naming methods re-runs only those and merges them into the existing results file.
"""
import json, os, sys
import numpy as np

from config import test_set, RESULTS
from baselines import metrics
from methods import all_estimators, MAIN

SWEEPS = {
    "noise_sd": [0.25, 0.5, 1.0, 1.5],
    "select": [0.0, 0.5, 1.0, 2.0],
    "t_pre": [6, 10, 19, 30, 40],
    "n_donors": [10, 20, 38, 60],
}


def main(n, only=()):
    est = all_estimators(neural_names=("Milestone (GRU-dist)", "+ donor self-attn",
                                       "Attn-SDID (mixed shapes)", MAIN))
    out = {}
    if only:
        est = {k: v for k, v in est.items() if k in only}
        prev = json.load(open(f"{RESULTS}/sweeps.json"))
        assert prev["n_panels"] == n
        out = prev["sweeps"]
    for axis, values in SWEEPS.items():
        out.setdefault(axis, {})
        for v in values:
            d = test_set("standard", n=n, **{axis: v})
            row = out[axis].get(str(v), {})
            for name, f in est.items():
                if name.startswith("Milestone") and d["y0_pre"].shape[2] != 19:
                    continue
                m = metrics(f(d["y0_pre"], d["y0_post"]), d["y0_post"][:, 0])
                row[name] = {"att_rmse": m["att_rmse"], "att_rmse_se": m["att_rmse_se"],
                             "att_bias": m["att_bias"]}
            out[axis][str(v)] = row
            print(axis, v, {k: round(r["att_rmse"], 3) for k, r in row.items()}, flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    json.dump({"n_panels": n, "sweeps": out}, open(f"{RESULTS}/sweeps.json", "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000, tuple(sys.argv[2:]))
