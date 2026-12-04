"""One interface for every estimator: f(y_pre, y_post) -> predicted untreated target path.

y_pre [B, N0+1, T0], y_post [B, N0+1, T1] with unit 0 = target. No estimator reads
row 0 of y_post. Neural models are loaded from runs/ and averaged over training seeds.
"""
import glob, json, os
import numpy as np

from config import RESULTS

from baselines import did, synthetic_control, sdid, augmented_sc
import synctwin_np
import neural_sdid_np as milestone
import neural_attn_np as attn


def _blank_target(y_post):
    y = np.array(y_post, dtype=float, copy=True)
    y[:, 0] = 0.0
    return y


def load_runs(prefix, runs_dir="runs"):
    """All seeds of one trained configuration, e.g. prefix='attn-full-multi'."""
    paths = sorted(glob.glob(f"{runs_dir}/{prefix}_seed*.npz"))
    return [dict(np.load(p)) for p in paths]


def milestone_predict(models):
    def f(y_pre, y_post):
        return np.mean([milestone.predict(m, y_pre, _blank_target(y_post))[0] for m in models], axis=0)
    return f


def attn_predict(models):
    def f(y_pre, y_post):
        return np.mean([attn.predict(m, y_pre, y_post)[0] for m in models], axis=0)
    return f


BASELINES = {
    "DiD": lambda a, b: did(a, _blank_target(b)),
    "SC": lambda a, b: synthetic_control(a, _blank_target(b))[0],
    "SDID": lambda a, b: sdid(a, _blank_target(b))[0],
    "ASCM": lambda a, b: augmented_sc(a, _blank_target(b))[0],
    "SyncTwin": lambda a, b: synctwin_np.fit_predict(a, _blank_target(b)),
}

# Display names used in tables and figures.
NEURAL = {
    "Milestone (GRU-dist)": ("milestone", "mu0"),
    "+ time attention": ("attn", "attn-time"),
    "+ pairwise inputs": ("attn", "attn-pair"),
    "+ donor self-attn": ("attn", "attn-full"),
    "Attn-SDID (mixed shapes)": ("attn", "attn-full-multi"),            # (a) T1 = 12
    "Attn-SDID (varied T1)": ("attn", "attn-full-multi-t1"),            # (b)
}
# The two post-period variants in the report. A horizon-conditioned variant
# (train_attn.py --horizon, checkpoints runs/attn-full-multi-t1-hc_seed*.npz) was also
# trained; it is not part of the reported study and no experiment script loads it.
VARIANTS_T1 = {"a": "Attn-SDID (mixed shapes)", "b": "Attn-SDID (varied T1)"}


def _chosen():
    """The main model is the variant chosen on validation loss by select_variant.py."""
    path = os.path.join(RESULTS, "selection.json")
    if os.path.exists(path):
        return VARIANTS_T1[json.load(open(path))["chosen"]]
    return VARIANTS_T1["a"]


MAIN = _chosen()
MAIN_PREFIX = NEURAL[MAIN][1]


def neural_estimators(names=None, ensemble=True):
    """{name: f} for trained neural models. With ensemble=False, {name: [f per seed]}."""
    out = {}
    for name, (kind, prefix) in NEURAL.items():
        if names is not None and name not in names:
            continue
        models = load_runs(prefix)
        if not models:
            continue
        wrap = milestone_predict if kind == "milestone" else attn_predict
        out[name] = wrap(models) if ensemble else [wrap([m]) for m in models]
    return out


def all_estimators(neural_names=(MAIN,)):
    est = dict(BASELINES)
    est.update(neural_estimators(neural_names))
    return est
