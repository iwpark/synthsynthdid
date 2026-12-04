"""Train one attention Neural SDID model.

Usage: python train_attn.py --variant full --seed 0 [--multi] [--mu 0] [--hidden 16]
  --variant time : GRU encoder + attention unit head + time attention
            pair : + pairwise (target-relative) encoder inputs
            full : + donor self-attention
  --multi        : train on the mixed (N0, T0) shapes in config.MULTI_SHAPES
  --vary-t1      : with --multi, give every panel its own T1 ~ U{3..15} (config.T1_MIN/MAX)
  --horizon      : time-attention coefficients theta_j = a_j + b_j log(T1)
"""
import argparse, json, os, time
import numpy as np
from config import train_val, train_val_multi, train_val_multi_t1
from neural_attn_np import train

VARIANTS = {"time": dict(pairwise=False, self_attn=False),
            "pair": dict(pairwise=True, self_attn=False),
            "full": dict(pairwise=True, self_attn=True)}

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=VARIANTS, default="full")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--multi", action="store_true")
ap.add_argument("--vary-t1", action="store_true")
ap.add_argument("--horizon", action="store_true")
ap.add_argument("--mu", type=float, default=0.0)
ap.add_argument("--hidden", type=int, default=16)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--out", default="runs")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
assert not args.vary_t1 or args.multi, "--vary-t1 needs --multi"
tag = (f"attn-{args.variant}{'-multi' if args.multi else ''}"
       f"{'-t1' if args.vary_t1 else ''}{'-hc' if args.horizon else ''}"
       f"{'' if args.hidden == 16 else f'-h{args.hidden}'}"
       f"{'' if args.mu == 0 else f'-mu{args.mu:g}'}_seed{args.seed}")
if args.vary_t1:
    tr, va = train_val_multi_t1()
elif args.multi:
    tr, va = train_val_multi()
else:
    t, v = train_val()
    tr, va = [t], [v]
start = time.time()
params, hist = train(tr, va, hidden=args.hidden, proj=args.hidden, mu=args.mu,
                     epochs=args.epochs, seed=args.seed, horizon=args.horizon,
                     **VARIANTS[args.variant])
np.savez(os.path.join(args.out, tag + ".npz"), **params)
json.dump({"history": hist, "seconds": time.time() - start, "args": vars(args)},
          open(os.path.join(args.out, tag + ".json"), "w"))
print("done", tag, round(time.time() - start), "s")
