"""Real data: California's Proposition 99 (Abadie et al. 2010; synthdid R package data).

1. ATT estimate for California with each method, plus the placebo standard error of
   Arkhangelsky et al. (2021, Alg. 4): re-run the estimator with each control state as
   the "treated" unit (the other 37 controls as donors) and take the s.d. of the 38
   placebo estimates.
2. Placebo-in-space error: those 38 placebo estimates have a true effect of 0, so their
   RMSE is a real-data error measure.
3. Placebo-in-time (backdating): pretend treatment started in 1980..1986 and use only
   1970-1988 data, with every state in turn as the target. Again the true effect is 0.
   This needs pre-periods of length 10..16, so only estimators that accept any T0 run.

Usage: python exp_prop99.py [data/california_prop99.csv]   -> results_t1/prop99.json (config.RESULTS)
"""
import json, os, sys
import numpy as np
import pandas as pd

from baselines import sdid, synthetic_control
import neural_attn_np as attn
from config import RESULTS
from methods import BASELINES, neural_estimators, load_runs, MAIN, MAIN_PREFIX

TREAT_YEAR, FIRST_YEAR = 1989, 1970
FAKE_YEARS = list(range(1980, 1987))


def load_panel(path):
    df = pd.read_csv(path, sep=None, engine="python")
    wide = df.pivot(index="State", columns="Year", values="PacksPerCapita")
    treated = df.loc[df["treated"] == 1, "State"].unique()
    assert len(treated) == 1
    order = [treated[0]] + [s for s in wide.index if s != treated[0]]
    return order, wide.columns.to_numpy(), wide.loc[order].to_numpy(dtype=float)


def as_target(Y, i, others):
    """Stack unit i first, then `others` as donors: [1, N, T]."""
    return np.concatenate([Y[i:i + 1], Y[others]])[None]


def main(path):
    states, years, Y = load_panel(path)
    t0 = int((years < TREAT_YEAR).sum())
    n_ctrl = len(states) - 1
    print(f"{len(states)} states, T0={t0}, T1={len(years) - t0}")

    est = dict(BASELINES)
    est.update(neural_estimators())   # every trained neural configuration (seed ensembles)
    out = {"states": states, "years": years.tolist(), "california": Y[0].tolist(), "methods": {}}

    # placebo panels: control j as target, the other controls as donors (California dropped)
    ctrl = np.arange(1, len(states))
    plc = np.concatenate([as_target(Y, j, ctrl[ctrl != j]) for j in ctrl])
    for name, f in est.items():
        yhat = f(Y[None, :, :t0], Y[None, :, t0:])[0]
        att = float((Y[0, t0:] - yhat).mean())
        tau_p = (plc[:, 0, t0:] - f(plc[:, :, :t0], plc[:, :, t0:])).mean(axis=1)
        out["methods"][name] = {
            "att": att,
            "placebo_se": float(np.std(tau_p)),
            "placebo_rmse": float(np.sqrt((tau_p ** 2).mean())),
            "counterfactual": yhat.tolist(),
        }
        print(f"  {name:26s} ATT {att:+7.2f}  placebo SE {np.std(tau_p):5.2f}  "
              f"placebo RMSE {np.sqrt((tau_p ** 2).mean()):5.2f}")

    # placebo-in-time on pre-1989 data; every state (incl. California) in turn is the target
    pre = Y[:, :t0]
    units = np.arange(len(states))
    out["backdating"] = {"fake_years": FAKE_YEARS, "methods": {}}
    for name, f in est.items():
        if name.startswith("Milestone"):
            continue   # its time weights are a fixed-length vector: T0 must be 19
        errs = []
        for fy in FAKE_YEARS:
            tf = fy - FIRST_YEAR
            P = np.concatenate([as_target(pre, i, units[units != i]) for i in units])
            errs.append((P[:, 0, tf:] - f(P[:, :, :tf], P[:, :, tf:])).mean(axis=1))
        errs = np.array(errs)                       # [years, states]
        out["backdating"]["methods"][name] = {
            "rmse": float(np.sqrt((errs ** 2).mean())),
            "rmse_by_year": np.sqrt((errs ** 2).mean(axis=1)).tolist(),
            "t1_by_year": [TREAT_YEAR - fy for fy in FAKE_YEARS],
            "t0_by_year": [fy - FIRST_YEAR for fy in FAKE_YEARS],
        }
        print(f"  backdating {name:26s} RMSE {np.sqrt((errs ** 2).mean()):5.2f}")

    # weights on California for the interpretability figure
    yp, yq = Y[None, :, :t0], Y[None, :, t0:].copy()
    yq[:, 0] = 0.0
    _, w_sc = synthetic_control(yp, yq)
    _, w_sd, lam_sd = sdid(yp, yq)
    models = load_runs(MAIN_PREFIX)
    ws, lams = zip(*[attn.predict(m, yp, yq)[1:] for m in models])
    out["weights"] = {"SC": w_sc[0].tolist(), "SDID": w_sd[0].tolist(),
                      "SDID_lambda": lam_sd[0].tolist(),
                      MAIN: np.mean(ws, axis=0)[0].tolist(),
                      MAIN + "_lambda": np.mean(lams, axis=0)[0].tolist()}
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(f"{RESULTS}/prop99.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/california_prop99.csv")
