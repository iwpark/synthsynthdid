"""Simplified SyncTwin (Qian et al., NeurIPS 2021) in NumPy, fit separately to every panel.

SyncTwin learns a representation of each unit's pre-treatment history from the control
units of the dataset being analysed, then builds a "synthetic twin" of the treated unit
by matching it to the controls in representation space with convex weights.

Per panel (unit 0 = target, units 1..N0 = donors), on standardized outcomes:
    c_k      = GRU(x_k)                     x_k = [y_k, dy_k] over the pre-period
    loss     = mean_k ||c_k Q + q - y_k,post||^2 / T1          (prognostic, donors only)
             + lam_r * mean_k ||c_k R + r - y_k,pre||^2 / T0   (reconstruction)
    b        = argmin_{b in simplex} ||c_0 - sum_k b_k c_k||^2  (matching)
    yhat_0t  = sum_k b_k y_kt,  t > T0

Simplifications relative to the paper: a linear (not recurrent) decoder, no covariates
or irregular sampling, matching by exact simplex least squares, and a fixed number of
full-batch Adam steps (there are only N0 training sequences per panel, so no
validation split). Everything is batched over panels: each panel has its own
independent parameters (leading dimension B).
"""
import numpy as np

from neural_sdid_np import sigmoid, standardize
from baselines import simplex_least_squares


def _features(y):
    """[B, N, T0] -> [B, N, T0, 2] (level, first difference)."""
    dy = np.concatenate([np.zeros_like(y[..., :1]), np.diff(y, axis=-1)], axis=-1)
    return np.stack([y, dy], axis=-1)


def init_params(B, t_pre, t_post, hidden, rng):
    s = 1.0 / np.sqrt(hidden)
    u = lambda *shape: rng.uniform(-s, s, size=(B,) + shape)
    return {"W": u(2, 3 * hidden), "U": u(hidden, 3 * hidden), "b": np.zeros((B, 3 * hidden)),
            "bhn": np.zeros((B, hidden)), "Q": u(hidden, t_post), "q": np.zeros((B, t_post)),
            "R": u(hidden, t_pre), "r": np.zeros((B, t_pre))}


def encode(params, x, need_cache=False):
    """x [B, N, T0, F] -> final hidden states [B, N, d] (and per-step cache)."""
    B, N, T0, _ = x.shape
    d = params["U"].shape[1]
    h = np.zeros((B, N, d))
    steps = []
    for t in range(T0):
        gx = np.einsum("bnf,bfg->bng", x[:, :, t], params["W"]) + params["b"][:, None]
        gh = np.einsum("bnd,bdg->bng", h, params["U"])
        r = sigmoid(gx[..., :d] + gh[..., :d])
        z = sigmoid(gx[..., d:2 * d] + gh[..., d:2 * d])
        hn = gh[..., 2 * d:] + params["bhn"][:, None]
        n = np.tanh(gx[..., 2 * d:] + r * hn)
        if need_cache:
            steps.append((h, r, z, n, hn))
        h = (1 - z) * n + z * h
    return h, steps


def loss_and_grads(params, x, y_pre, y_post, lam_r):
    """Per-panel loss [B] and gradients for donors' sequences x [B, N0, T0, F]."""
    B, N0, T0, _ = x.shape
    T1 = y_post.shape[2]
    d = params["U"].shape[1]
    c, steps = encode(params, x, need_cache=True)
    ep = np.einsum("bnd,bdt->bnt", c, params["Q"]) + params["q"][:, None] - y_post
    er = np.einsum("bnd,bdt->bnt", c, params["R"]) + params["r"][:, None] - y_pre
    loss = (ep ** 2).mean(axis=(1, 2)) + lam_r * (er ** 2).mean(axis=(1, 2))

    g = {}
    dep = 2 * ep / (N0 * T1)
    der = 2 * lam_r * er / (N0 * T0)
    g["Q"] = np.einsum("bnd,bnt->bdt", c, dep)
    g["q"] = dep.sum(axis=1)
    g["R"] = np.einsum("bnd,bnt->bdt", c, der)
    g["r"] = der.sum(axis=1)
    dh = np.einsum("bnt,bdt->bnd", dep, params["Q"]) + np.einsum("bnt,bdt->bnd", der, params["R"])
    for k in ("W", "U", "b", "bhn"):
        g[k] = np.zeros_like(params[k])
    U = params["U"]
    for t in range(T0 - 1, -1, -1):
        h_prev, r, z, n, hn = steps[t]
        dn = dh * (1 - z)
        dz = dh * (h_prev - n)
        dan = dn * (1 - n ** 2)
        dhn = dan * r
        dar = dan * hn * r * (1 - r)
        daz = dz * z * (1 - z)
        dgx = np.concatenate([dar, daz, dan], axis=2)
        dgh = np.concatenate([dar, daz, dhn], axis=2)
        g["W"] += np.einsum("bnf,bng->bfg", x[:, :, t], dgx)
        g["b"] += dgx.sum(axis=1)
        g["U"] += np.einsum("bnd,bng->bdg", h_prev, dgh)
        g["bhn"] += dhn.sum(axis=1)
        dh = dh * z + np.einsum("bng,bdg->bnd", dgh, U)
    return loss, g


def fit_predict(y_pre, y_post, hidden=16, steps=50, lr=1e-2, lam_r=1.0, seed=0,
                batch=500, return_weights=False):
    """Fit one SyncTwin per panel and return the target's predicted untreated post path.

    Defaults (d=16, 50 Adam steps, lam_r=1) were chosen on 300 simulated validation panels
    (tune_synctwin.py, results/synctwin_tuning_*.json); more steps overfit the N0 donors.

    y_pre [B, N0+1, T0], y_post [B, N0+1, T1]; row 0 of y_post is never read."""
    preds, weights = [], []
    for i in range(0, len(y_pre), batch):
        yp, yq = y_pre[i:i + batch], np.array(y_post[i:i + batch], dtype=float)
        yq[:, 0] = 0.0
        zp, zq, m, s = standardize(yp, yq)
        B, N, T0 = zp.shape
        rng = np.random.default_rng(seed + i)
        params = init_params(B, T0, zq.shape[2], hidden, rng)
        x = _features(zp)
        mom = {k: np.zeros_like(v) for k, v in params.items()}
        vel = {k: np.zeros_like(v) for k, v in params.items()}
        for step in range(1, steps + 1):
            _, g = loss_and_grads(params, x[:, 1:], zp[:, 1:], zq[:, 1:], lam_r)
            norm = np.sqrt(sum((v.reshape(B, -1) ** 2).sum(axis=1) for v in g.values()))
            clip = np.minimum(1.0, 5.0 / (norm + 1e-12))
            for k in params:
                gk = g[k] * clip.reshape((B,) + (1,) * (g[k].ndim - 1))
                mom[k] = 0.9 * mom[k] + 0.1 * gk
                vel[k] = 0.999 * vel[k] + 0.001 * gk ** 2
                params[k] = params[k] - lr * (mom[k] / (1 - 0.9 ** step)) / (
                    np.sqrt(vel[k] / (1 - 0.999 ** step)) + 1e-8)
        c, _ = encode(params, x)
        b = simplex_least_squares(np.swapaxes(c[:, 1:], 1, 2), c[:, 0], iters=2000)
        preds.append(np.einsum("bn,bnt->bt", b, zq[:, 1:]) * s[:, None] + m[:, None])
        weights.append(b)
    pred = np.concatenate(preds)
    return (pred, np.concatenate(weights)) if return_weights else pred


def grad_check(seed=0):
    rng = np.random.default_rng(seed)
    B, N0, T0, T1, d = 2, 4, 5, 3, 3
    y_pre, y_post = rng.normal(size=(B, N0, T0)), rng.normal(size=(B, N0, T1))
    params = init_params(B, T0, T1, d, rng)
    for k in params:
        params[k] = params[k] + 0.3 * rng.normal(size=params[k].shape)
    x = _features(y_pre)
    _, g = loss_and_grads(params, x, y_pre, y_post, 0.7)
    worst = 0.0
    for k, v in params.items():
        flat = v.reshape(-1)
        num = np.zeros_like(flat)
        for j in range(flat.size):
            old = flat[j]
            flat[j] = old + 1e-6
            lp = loss_and_grads(params, x, y_pre, y_post, 0.7)[0].sum()
            flat[j] = old - 1e-6
            lm = loss_and_grads(params, x, y_pre, y_post, 0.7)[0].sum()
            flat[j] = old
            num[j] = (lp - lm) / 2e-6
        worst = max(worst, np.abs(num - g[k].reshape(-1)).max() / (np.abs(num).max() + 1e-12))
    return worst


if __name__ == "__main__":
    print("max relative gradient error:", f"{grad_check():.2e}")
