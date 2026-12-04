"""Shared experiment configuration: dataset sizes, seeds, and panel shapes (split by panel)."""
from dataclasses import replace

import numpy as np

from sim import REGIMES, simulate

N_TRAIN, N_VAL, N_TEST = 20000, 2000, 2000
TRAIN_REGIME = "standard"
TEST_REGIMES = ["standard", "high_noise", "nonlinear"]  # last two never seen in training
TEST_SEEDS = {"standard": 11, "high_noise": 12, "nonlinear": 13}

# Mixed-shape training for the attention model: (N0 donors, T0 pre-periods) per group.
# Prop 99's shape (38, 19) is one of eight groups; the others cover shorter/longer
# pre-periods and smaller/larger donor pools.
MULTI_SHAPES = [(38, 19), (38, 8), (38, 12), (38, 30), (15, 19), (25, 24), (50, 16), (60, 10)]


def train_val():
    return (simulate(REGIMES[TRAIN_REGIME], N_TRAIN, seed=1),
            simulate(REGIMES[TRAIN_REGIME], N_VAL, seed=2))


def train_val_multi():
    """Same total size as train_val(), split evenly over MULTI_SHAPES."""
    base = REGIMES[TRAIN_REGIME]
    n_tr, n_va = N_TRAIN // len(MULTI_SHAPES), N_VAL // len(MULTI_SHAPES)
    tr, va = [], []
    for i, (n0, t0) in enumerate(MULTI_SHAPES):
        reg = replace(base, n_donors=n0, t_pre=t0)
        tr.append(simulate(reg, n_tr, seed=100 + i))
        va.append(simulate(reg, n_va, seed=200 + i))
    return tr, va


def test_set(name, n=N_TEST, **overrides):
    reg = replace(REGIMES[name], **overrides) if overrides else REGIMES[name]
    return simulate(reg, n, seed=TEST_SEEDS[name])


# ----------------------------------------------------------------------------- varied T1
# Each training / validation panel gets its own post-period length T1 ~ Uniform{3..15}.
# The range was fixed before looking at any results (not tuned to Prop 99 backdating).
T1_MIN, T1_MAX = 3, 15
VARIED_T1_TEST_SEED = 14

# Outputs of the varied-T1 study go here; the original results/, tables/, figures/ are
# never overwritten.
RESULTS, TABLES, FIGURES = "results_t1", "tables_t1", "figures_t1"


def split_by_t1(d, t1, extra=None):
    """Split a simulate() dict (simulated with t_post = T1_MAX) into one group per T1 value.

    A panel with post-period length t is the first t post-periods of the longer panel. The
    factors and beta are random walks and the noise is AR(1), so they are causal, and the
    treated unit is selected on loadings only; the truncated panel therefore has exactly
    the distribution of a panel simulated with t_post = t."""
    groups = []
    for t in sorted(set(t1.tolist())):
        m = t1 == t
        g = {"y0_pre": d["y0_pre"][m], "y0_post": d["y0_post"][m][:, :, :t], "tau": d["tau"][m],
             "y_post_obs_target": d["y_post_obs_target"][m][:, :t]}
        if extra:
            g.update(extra)
        g["t1"] = int(t)
        groups.append(g)
    return groups


def draw_t1(n, seed):
    return np.random.default_rng(seed).integers(T1_MIN, T1_MAX + 1, size=n)


def train_val_multi_t1():
    """Mixed (N0, T0) shapes as in train_val_multi(), plus a per-panel T1 ~ U{3..15}.

    Same totals (20,000 / 2,000). Returns lists of groups that share (N0, T0, T1), so every
    minibatch shares one T1."""
    base = REGIMES[TRAIN_REGIME]
    n_tr, n_va = N_TRAIN // len(MULTI_SHAPES), N_VAL // len(MULTI_SHAPES)
    tr, va = [], []
    for i, (n0, t0) in enumerate(MULTI_SHAPES):
        reg = replace(base, n_donors=n0, t_pre=t0, t_post=T1_MAX)
        info = {"n0": n0, "t0": t0}
        tr += split_by_t1(simulate(reg, n_tr, seed=300 + i), draw_t1(n_tr, 500 + i), info)
        va += split_by_t1(simulate(reg, n_va, seed=400 + i), draw_t1(n_va, 600 + i), info)
    return tr, va


def test_set_varied_t1(n=N_TEST):
    """Standard regime at the Prop 99 shape (N0=38, T0=19) with per-panel T1 ~ U{3..15}."""
    reg = replace(REGIMES["standard"], t_post=T1_MAX)
    return split_by_t1(simulate(reg, n, seed=VARIED_T1_TEST_SEED),
                       draw_t1(n, VARIED_T1_TEST_SEED + 1000))
