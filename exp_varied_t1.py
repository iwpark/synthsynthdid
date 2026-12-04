"""Varied-T1 test set: SDID vs the T1 variants (a) and (b).

2,000 standard-regime panels at the Prop 99 shape (N0 = 38, T0 = 19), each with its own
post-period length T1 ~ U{3..15} (config.test_set_varied_t1, seed 14). Neural results are
the mean over 3 seeds of each seed's metric; paired tests average each panel's squared
effect error over seeds first (as in evaluate.py). Path RMSE averages each panel's
squared path error over its own T1, so every panel counts equally.
Writes results_t1/varied_t1.json. Usage: python exp_varied_t1.py
"""
import json, os
import numpy as np

from baselines import sdid
from config import RESULTS, test_set_varied_t1
from methods import NEURAL, VARIANTS_T1, attn_predict, load_runs, _blank_target

BINS = [("3-5", 3, 5), ("6-8", 6, 8), ("9-11", 9, 11), ("12-15", 12, 15)]


def summarize(att_err, path_sq):
    return {"att_rmse": float(np.sqrt((att_err ** 2).mean())), "att_bias": float(att_err.mean()),
            "path_rmse": float(np.sqrt(path_sq.mean()))}


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))), "n": int(len(d))}


def main():
    groups = test_set_varied_t1()
    t1 = np.concatenate([[g["t1"]] * len(g["tau"]) for g in groups])
    ests = {"SDID": [lambda a, b: sdid(a, _blank_target(b))[0]]}
    for v, name in VARIANTS_T1.items():
        ests[name] = [attn_predict([m]) for m in load_runs(NEURAL[name][1])]

    att, path = {}, {}                     # name -> [n_seeds, panels]
    for name, fs in ests.items():
        att[name], path[name] = [], []
        for f in fs:
            ae, ps = [], []
            for g in groups:
                err = g["y0_post"][:, 0] - f(g["y0_pre"], g["y0_post"])
                ae.append(err.mean(axis=1))
                ps.append((err ** 2).mean(axis=1))
            att[name].append(np.concatenate(ae))
            path[name].append(np.concatenate(ps))
        att[name], path[name] = np.array(att[name]), np.array(path[name])

    out = {"n_panels": int(len(t1)), "t1_counts": {int(k): int((t1 == k).sum()) for k in np.unique(t1)},
           "methods": {}}
    for name in ests:
        A, Pth = att[name], path[name]
        per_seed = [summarize(A[s], Pth[s]) for s in range(len(A))]
        res = {k: {"mean": float(np.mean([m[k] for m in per_seed])),
                   "sd": float(np.std([m[k] for m in per_seed], ddof=1)) if len(A) > 1 else 0.0}
               for k in per_seed[0]}
        res["n_seeds"] = len(A)
        sq = (A ** 2).mean(axis=0)
        if name != "SDID":
            res["mse_diff_vs_sdid"] = paired(sq, att["SDID"][0] ** 2)
            res["ensemble_att_rmse"] = float(np.sqrt((A.mean(axis=0) ** 2).mean()))
        res["by_t1_bin"] = {}
        for lab, lo, hi in BINS:
            m = (t1 >= lo) & (t1 <= hi)
            b = {"n": int(m.sum()),
                 "att_rmse": float(np.mean([np.sqrt((A[s, m] ** 2).mean()) for s in range(len(A))]))}
            if name != "SDID":
                b["mse_diff_vs_sdid"] = paired(sq[m], att["SDID"][0, m] ** 2)
            res["by_t1_bin"][lab] = b
        res["by_t1"] = {int(k): float(np.mean([np.sqrt((A[s, t1 == k] ** 2).mean()) for s in range(len(A))]))
                        for k in np.unique(t1)}
        out["methods"][name] = res
        d = res.get("mse_diff_vs_sdid")
        print(f"{name:34s} rmse {res['att_rmse']['mean']:.3f}  bias {res['att_bias']['mean']:+.3f}  "
              f"path {res['path_rmse']['mean']:.3f}"
              + (f"  dMSE vs SDID {d['mean']:+.4f} (se {d['se']:.4f})" if d else ""))
        print("   by T1 bin:", {k: round(v["att_rmse"], 3) for k, v in res["by_t1_bin"].items()})
    # (b) vs (a), paired over panels
    a, b = (VARIANTS_T1[k] for k in "ab")
    out["b_minus_a_sq"] = paired((att[b] ** 2).mean(0), (att[a] ** 2).mean(0))
    print(out["b_minus_a_sq"])
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(f"{RESULTS}/varied_t1.json", "w"), indent=1)


if __name__ == "__main__":
    main()
