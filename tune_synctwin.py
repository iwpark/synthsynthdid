"""Choose SyncTwin's hyperparameters on simulated *validation* panels (never the test set).

Usage: python tune_synctwin.py HIDDEN [STEPS ...] -> results/synctwin_tuning_h{HIDDEN}_s{...}.json
"""
import json, os, sys, time
from config import train_val
from baselines import metrics
from synctwin_np import fit_predict

hidden = int(sys.argv[1])
_, va = train_val()
d = {k: v[:300] for k, v in va.items()}
out = []
step_grid = [int(a) for a in sys.argv[2:]] or [100, 300, 600]
for steps in step_grid:
    for lam_r in [0.0, 1.0]:
        t = time.time()
        yh = fit_predict(d["y0_pre"], d["y0_post"], hidden=hidden, steps=steps, lam_r=lam_r)
        m = metrics(yh, d["y0_post"][:, 0])
        out.append({"hidden": hidden, "steps": steps, "lam_r": lam_r, **m,
                    "seconds": time.time() - t})
        print(out[-1], flush=True)
os.makedirs("results", exist_ok=True)
json.dump(out, open(f"results/synctwin_tuning_h{hidden}_s{'-'.join(map(str, step_grid))}.json", "w"), indent=1)
