"""Choose between the T1 variants on VALIDATION loss only (never test or Prop 99 data).

  (a) attn-full-multi        : mixed (N0, T0) shapes, T1 = 12 (existing checkpoints)
  (b) attn-full-multi-t1     : mixed (N0, T0) shapes, per-panel T1 ~ U{3..15}

Rule (fixed before training): the variant with the lowest mean (over 3 seeds) validation
post-period MSE on the varied-T1 validation panels (2,000 panels; each panel's MSE is
averaged over its own T1, then panels are averaged with equal weight). The T1 = 12
mixed-shape validation loss is reported alongside for reference only.
Writes results_t1/selection.json. Usage: python select_variant.py
"""
import json, os
import numpy as np

import neural_attn_np as attn
from config import RESULTS, train_val_multi, train_val_multi_t1
from neural_sdid_np import standardize

PREFIX = {"a": "attn-full-multi", "b": "attn-full-multi-t1"}


def val_loss(params, groups):
    return attn._post_mse(params, [standardize(g["y0_pre"], g["y0_post"])[:2] for g in groups])


def main():
    va_t1 = train_val_multi_t1()[1]
    va_12 = train_val_multi()[1]
    out = {"rule": __doc__.split("Rule")[1].split("Writes")[0].strip(), "variants": {}}
    for v, prefix in PREFIX.items():
        rows = []
        for s in range(3):
            params = dict(np.load(f"runs/{prefix}_seed{s}.npz"))
            hist = json.load(open(f"runs/{prefix}_seed{s}.json"))["history"]
            rows.append({"seed": s, "val_varied_t1": float(val_loss(params, va_t1)),
                         "val_t1_12": float(val_loss(params, va_12)),
                         "epochs": len(hist), "n_params": int(sum(x.size for x in params.values()))})
        agg = {k: {"mean": float(np.mean([r[k] for r in rows])),
                   "sd": float(np.std([r[k] for r in rows], ddof=1))}
               for k in ["val_varied_t1", "val_t1_12"]}
        out["variants"][v] = {"prefix": prefix, "seeds": rows, **agg}
        print(v, prefix, {k: f"{agg[k]['mean']:.4f} (sd {agg[k]['sd']:.4f})" for k in agg},
              [round(r["val_varied_t1"], 4) for r in rows])
    out["chosen"] = min(out["variants"], key=lambda v: out["variants"][v]["val_varied_t1"]["mean"])
    print("chosen:", out["chosen"])
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(f"{RESULTS}/selection.json", "w"), indent=1)


if __name__ == "__main__":
    main()
