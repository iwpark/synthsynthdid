"""Main simulation table: every method on the held-out test panels of each regime.

All neural models were trained on the `standard` regime only, so `high_noise` and
`nonlinear` test robustness to a shifted data-generating process.
Writes results_t1/main.json (config.RESULTS). Usage: python evaluate.py
"""
import json, os
import numpy as np

from config import TEST_REGIMES, test_set, RESULTS
from baselines import did, synthetic_control, sdid, augmented_sc, metrics
import synctwin_np
import neural_sdid_np as milestone
import neural_attn_np as attn
from methods import NEURAL, load_runs


def eff_n(w):
    """Effective number of donors, 1 / sum_k w_k^2, averaged over panels."""
    return float((1.0 / (w ** 2).sum(axis=1)).mean())


def run_neural(kind, params, y_pre, y_post_in):
    if kind == "milestone":
        yhat, w = milestone.predict(params, y_pre, y_post_in)
        lam = np.exp(params["eta"] - params["eta"].max())
        lam = np.broadcast_to(lam / lam.sum(), (len(y_pre), len(lam)))
    else:
        yhat, w, lam = attn.predict(params, y_pre, y_post_in)
    return yhat, w, lam


def main():
    os.makedirs(RESULTS, exist_ok=True)
    results = {}
    for regime in TEST_REGIMES:
        d = test_set(regime)
        y_pre, y_post, y0 = d["y0_pre"], d["y0_post"], d["y0_post"][:, 0]
        y_post_in = y_post.copy()
        y_post_in[:, 0] = 0.0          # the target's post outcomes are never an input
        res = {}
        res["DiD"] = metrics(did(y_pre, y_post_in), y0)
        yh, w_sc = synthetic_control(y_pre, y_post_in)
        res["SC"] = dict(metrics(yh, y0), eff_donors=eff_n(w_sc))
        yh, w_sdid, lam_sdid = sdid(y_pre, y_post_in)
        res["SDID"] = dict(metrics(yh, y0), eff_donors=eff_n(w_sdid),
                           lambda_mass_last5=float(lam_sdid[:, -5:].sum(axis=1).mean()))
        sq_sdid = (y0 - yh).mean(axis=1) ** 2
        for name, fit in [("ASCM", augmented_sc),
                          ("SyncTwin", lambda a, b: synctwin_np.fit_predict(a, b, return_weights=True))]:
            yh_b, w_b = fit(y_pre, y_post_in)
            dsq = (y0 - yh_b).mean(axis=1) ** 2 - sq_sdid
            res[name] = dict(metrics(yh_b, y0), eff_donors=eff_n(w_b),
                             mse_diff_vs_sdid={"mean": float(dsq.mean()),
                                               "se": float(dsq.std(ddof=1) / np.sqrt(len(dsq)))})

        for name, (kind, prefix) in NEURAL.items():
            runs = load_runs(prefix)
            if not runs:
                continue
            per_seed, preds, sq = [], [], []
            for params in runs:
                yhat, w, lam = run_neural(kind, params, y_pre, y_post_in)
                m = metrics(yhat, y0)
                m["eff_donors"] = eff_n(w)
                m["tv_to_sdid"] = float(0.5 * np.abs(w - w_sdid).sum(axis=1).mean())
                m["lambda_mass_last5"] = float(lam[:, -5:].sum(axis=1).mean())
                per_seed.append(m)
                preds.append(yhat)
                sq.append((y0 - yhat).mean(axis=1) ** 2)
            keys = ["att_rmse", "att_bias", "path_rmse", "eff_donors", "tv_to_sdid",
                    "lambda_mass_last5"]
            agg = {k: {"mean": float(np.mean([m[k] for m in per_seed])),
                       "sd": float(np.std([m[k] for m in per_seed], ddof=1))
                       if len(per_seed) > 1 else 0.0} for k in keys}
            dsq = np.mean(sq, axis=0) - sq_sdid    # paired, same panels as SDID
            agg["mse_diff_vs_sdid"] = {"mean": float(dsq.mean()),
                                       "se": float(dsq.std(ddof=1) / np.sqrt(len(dsq)))}
            agg["n_seeds"] = len(per_seed)
            agg["ensemble"] = metrics(np.mean(preds, axis=0), y0)
            res[name] = agg
        results[regime] = res

        print(regime)
        for k, v in res.items():
            if isinstance(v["att_rmse"], dict):
                print(f"  {k:26s} rmse={v['att_rmse']['mean']:.3f}±{v['att_rmse']['sd']:.3f} "
                      f"bias={v['att_bias']['mean']:+.3f} path={v['path_rmse']['mean']:.3f} "
                      f"effN={v['eff_donors']['mean']:.1f} | ens={v['ensemble']['att_rmse']:.3f} "
                      f"| dMSE vs SDID={v['mse_diff_vs_sdid']['mean']:+.4f} "
                      f"(se {v['mse_diff_vs_sdid']['se']:.4f})")
            else:
                print(f"  {k:26s} rmse={v['att_rmse']:.3f} (se {v['att_rmse_se']:.3f}) "
                      f"bias={v['att_bias']:+.3f} path={v['path_rmse']:.3f}")
    json.dump(results, open(f"{RESULTS}/main.json", "w"), indent=1)


if __name__ == "__main__":
    main()
