"""Extra checks reported in the final text. Writes results_t1/checks.json (config.RESULTS).

1. Paired tests of Attn-SDID against ridge augmented SC on the simulated test sets
   (per-seed squared errors averaged over seeds, as in evaluate.py).
2. Sensitivity of augmented SC to unit fixed effects (augsynth's default is none).
3. Paired comparisons of Attn-SDID and SDID on the two Prop 99 placebo tests, with
   standard errors clustered by placebo state.
4. (varied-T1 study) The same Prop 99 comparisons for each T1 variant (a), (b), and
   the backdating comparison broken down by fake start year (= post-period length T1).

The simulation comparisons (1) are run for the main model and for each T1 variant.
Usage: python exp_checks.py
"""
import json, os
import numpy as np

from baselines import augmented_sc, metrics
from config import TEST_REGIMES, test_set, RESULTS
from exp_prop99 import load_panel, as_target, FAKE_YEARS, FIRST_YEAR, TREAT_YEAR
from methods import BASELINES, NEURAL, VARIANTS_T1, attn_predict, load_runs, MAIN


def paired(a, b):
    """Mean and SE of a - b over matched units."""
    d = np.asarray(a) - np.asarray(b)
    return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "n": int(len(d))}


def main():
    names = list(dict.fromkeys([MAIN] + list(VARIANTS_T1.values())))
    runs = {k: load_runs(NEURAL[k][1]) for k in names}
    out = {"main": MAIN, "sim": {}, "sim_variants": {}, "prop99": {}, "prop99_variants": {}}

    for g in TEST_REGIMES:
        d = test_set(g)
        yp, yq, y0 = d["y0_pre"], d["y0_post"], d["y0_post"][:, 0]
        asc = {fe: augmented_sc(yp, yq, fixed_effects=fe)[0] for fe in (True, False)}
        out["sim_variants"][g] = {}
        for k in names:
            seeds = [attn_predict([m]) for m in runs[k]]
            sq_ours = np.mean([((y0 - f(yp, yq)).mean(axis=1)) ** 2 for f in seeds], axis=0)
            res = {}
            for fe in (True, False):
                key = "ascm_fe" if fe else "ascm_nofe"
                res[key] = {"att_rmse": metrics(asc[fe], y0)["att_rmse"],
                            "ours_minus_ascm_sq": paired(sq_ours, (y0 - asc[fe]).mean(axis=1) ** 2)}
            out["sim_variants"][g][k] = res
            if k == MAIN:
                out["sim"][g] = res
            print(g, k, {kk: round(v["ours_minus_ascm_sq"]["mean"], 4) for kk, v in res.items()})

    states, years, Y = load_panel("data/california_prop99.csv")
    t0 = int((years < TREAT_YEAR).sum())
    yp, yq = Y[None, :, :t0], Y[None, :, t0:].copy()
    yq[:, 0] = 0.0
    out["prop99"]["ascm_nofe_att"] = float((Y[0, t0:] - augmented_sc(yp, yq, fixed_effects=False)[0][0]).mean())
    est = {"SDID": BASELINES["SDID"]}
    est.update({k: attn_predict(runs[k]) for k in names})   # seed ensembles

    ctrl = np.arange(1, len(states))
    P = np.concatenate([as_target(Y, j, ctrl[ctrl != j]) for j in ctrl])
    sq = {k: ((P[:, 0, t0:] - f(P[:, :, :t0], P[:, :, t0:])).mean(axis=1)) ** 2 for k, f in est.items()}

    pre = Y[:, :t0]
    units = np.arange(len(states))
    back = {}                                            # [years, states] squared errors
    for k, f in est.items():
        errs = []
        for fy in FAKE_YEARS:
            tf = fy - FIRST_YEAR
            Pb = np.concatenate([as_target(pre, i, units[units != i]) for i in units])
            errs.append((Pb[:, 0, tf:] - f(Pb[:, :, :tf], Pb[:, :, tf:])).mean(axis=1) ** 2)
        back[k] = np.array(errs)

    for k in names:
        v = {"in_space_minus_sdid_sq": paired(sq[k], sq["SDID"]),
             "backdating_minus_sdid_sq": paired(back[k].mean(axis=0), back["SDID"].mean(axis=0)),
             "backdating_rmse": float(np.sqrt(back[k].mean())),
             "by_year": []}
        for i, fy in enumerate(FAKE_YEARS):
            v["by_year"].append({"fake_year": fy, "t0": fy - FIRST_YEAR, "t1": TREAT_YEAR - fy,
                                 "rmse": float(np.sqrt(back[k][i].mean())),
                                 "rmse_sdid": float(np.sqrt(back["SDID"][i].mean())),
                                 "minus_sdid_sq": paired(back[k][i], back["SDID"][i])})
        # pooled over the short (T1 = 3..5) and long (T1 = 7..9) fake horizons, by state
        for lab, ys in [("t1_3to5", [1984, 1985, 1986]), ("t1_6", [1983]), ("t1_7to9", [1980, 1981, 1982])]:
            ix = [FAKE_YEARS.index(y) for y in ys]
            v[lab] = {"rmse": float(np.sqrt(back[k][ix].mean())),
                      "rmse_sdid": float(np.sqrt(back["SDID"][ix].mean())),
                      "minus_sdid_sq": paired(back[k][ix].mean(axis=0), back["SDID"][ix].mean(axis=0))}
        out["prop99_variants"][k] = v
        print(k, json.dumps({kk: v[kk] for kk in ["in_space_minus_sdid_sq", "backdating_minus_sdid_sq",
                                                  "backdating_rmse"]}))
    out["prop99"]["in_space_ours_minus_sdid_sq"] = out["prop99_variants"][MAIN]["in_space_minus_sdid_sq"]
    out["prop99"]["backdating_ours_minus_sdid_sq"] = out["prop99_variants"][MAIN]["backdating_minus_sdid_sq"]
    # differences between variants on the same backdating panels (clustered by state)
    a, b = VARIANTS_T1["a"], VARIANTS_T1["b"]
    out["prop99"]["backdating_b_minus_a_sq"] = paired(back[b].mean(axis=0), back[a].mean(axis=0))
    out["prop99"]["backdating_b_minus_a_sq_by_year"] = [paired(back[b][i], back[a][i])
                                                        for i in range(len(FAKE_YEARS))]
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(f"{RESULTS}/checks.json", "w"), indent=1)


if __name__ == "__main__":
    main()
