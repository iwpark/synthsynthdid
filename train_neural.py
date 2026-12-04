"""Train one neural SDID model.  Usage: python train_neural.py --seed 0 --mu 0.0"""
import argparse, json, os, time
import numpy as np
from config import train_val
from neural_sdid_np import train

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mu", type=float, default=0.0, help="weight on the pre-period fit term")
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--out", default="runs")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
tag = f"mu{args.mu:g}_seed{args.seed}"
tr, va = train_val()
t = time.time()
params, hist = train(tr, va, mu=args.mu, epochs=args.epochs, seed=args.seed)
np.savez(os.path.join(args.out, tag + ".npz"), **params)
json.dump({"history": hist, "seconds": time.time() - t},
          open(os.path.join(args.out, tag + ".json"), "w"))
print("done", tag, round(time.time() - t), "s")
