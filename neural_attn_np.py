"""Attention Neural SDID in NumPy with hand-derived gradients.

This is the final-report model. It keeps the SDID output form of the milestone model
but replaces its two rigid parts:

  * unit weights come from attention instead of a fixed distance kernel, and the
    donor encoder can see the target (pairwise inputs) and the other donors
    (self-attention), so a donor's weight depends on the whole pool;
  * time weights come from a small attention rule over pre-periods instead of a
    learned vector of length T0, so one model runs on panels of any T0 and N0.

Per panel (unit 0 = target, units 1..N0 = donors), on standardized outcomes:

    x_k    = [y_k, dy_k] or, with pairwise inputs, [y_k, dy_k, g_k, dg_k],
             g_k = (y_k - y_0) demeaned over the pre-period
    h_k    = GRU(x_k)                                  unit fingerprint, R^d
    z      = h + softmax(h Wq (h Wk)' / sqrt d) h Wv   donor self-attention (optional)
    w_k    = softmax_k( (z_0 Cq) . (z_k Ck) / sqrt p ) unit weights (cross-attention)
    l_s    = th1 r_s + th2 log(1 + r_s) + th3 D_s,  lam = softmax_s(l)
             th_j = a_j (+ b_j log T1 with horizon conditioning; b initialized to 0)
             r_s = T0 - 1 - s (periods before treatment)
             D_s = mean_k (xc_ks - xc_k,post)^2, xc = donor outcomes centred across donors
    b_k    = sum_s lam_s y_ks
    yhat_t = b_0 + sum_k w_k (y_kt - b_k),  t > T0

Loss: post-period MSE on the target's untreated outcome (known in simulation),
plus mu times the pre-period fit of the weighted donors (optional).
"""
import numpy as np

from neural_sdid_np import standardize, sigmoid


# ----------------------------------------------------------------------------- features

def features(y_pre, pairwise):
    """[B, N, T0] standardized outcomes -> [B*N, T0, F] GRU inputs."""
    B, N, T0 = y_pre.shape
    pad = np.zeros((B, N, 1))
    dy = np.concatenate([pad, np.diff(y_pre, axis=2)], axis=2)
    chans = [y_pre, dy]
    if pairwise:
        g = y_pre - y_pre[:, :1]
        g = g - g.mean(axis=2, keepdims=True)
        dg = np.concatenate([pad, np.diff(g, axis=2)], axis=2)
        chans += [g, dg]
    return np.stack(chans, axis=-1).reshape(B * N, T0, len(chans))


def time_features(y_pre, y_post):
    """Per-panel time-attention features r_s, log(1+r_s), D_s, each [B, T0].

    Uses donors only (row 0 of y_post is never read)."""
    B, N, T0 = y_pre.shape
    r = np.broadcast_to(np.arange(T0 - 1, -1, -1, dtype=float), (B, T0))
    co_pre, co_post = y_pre[:, 1:], y_post[:, 1:].mean(axis=2)          # [B,N0,T0], [B,N0]
    xc = co_pre - co_pre.mean(axis=1, keepdims=True)
    pc = co_post - co_post.mean(axis=1, keepdims=True)
    D = ((xc - pc[:, :, None]) ** 2).mean(axis=1)                       # [B, T0]
    return np.stack([r, np.log1p(r), D], axis=-1)                        # [B, T0, 3]


# ----------------------------------------------------------------------------- params

def init_params(hidden=16, proj=16, pairwise=True, self_attn=True, horizon=False, seed=0):
    rng = np.random.default_rng(seed)
    s = 1.0 / np.sqrt(hidden)
    in_dim = 4 if pairwise else 2
    p = {
        "W": rng.uniform(-s, s, size=(in_dim, 3 * hidden)),
        "U": rng.uniform(-s, s, size=(hidden, 3 * hidden)),
        "b": np.zeros(3 * hidden),
        "bhn": np.zeros(hidden),
        "Cq": rng.uniform(-s, s, size=(hidden, proj)),
        "Ck": rng.uniform(-s, s, size=(hidden, proj)),
        "theta": np.array([-0.3, 0.0, 0.0]),   # a: recency, log recency, content
    }
    if horizon:
        # theta_j = a_j + b_j log(T1); b starts at 0, so training starts from the old rule
        p["theta_b"] = np.zeros(3)
    if self_attn:
        p["Wq"] = rng.uniform(-s, s, size=(hidden, hidden))
        p["Wk"] = rng.uniform(-s, s, size=(hidden, hidden))
        p["Wv"] = 0.1 * rng.uniform(-s, s, size=(hidden, hidden))
    return p


def config_of(params):
    return {"pairwise": params["W"].shape[0] == 4, "self_attn": "Wq" in params,
            "horizon": "theta_b" in params}


def time_theta(params, t1):
    """Effective time-attention coefficients for post-period length t1."""
    if "theta_b" in params:
        return params["theta"] + params["theta_b"] * np.log(t1)
    return params["theta"]


# ----------------------------------------------------------------------------- forward

def _gru_forward(params, x, need_cache):
    BN, T0, _ = x.shape
    d = params["U"].shape[0]
    h = np.zeros((BN, d))
    steps = []
    for t in range(T0):
        gx = x[:, t] @ params["W"] + params["b"]
        gh = h @ params["U"]
        r = sigmoid(gx[:, :d] + gh[:, :d])
        z = sigmoid(gx[:, d:2 * d] + gh[:, d:2 * d])
        hn = gh[:, 2 * d:] + params["bhn"]
        n = np.tanh(gx[:, 2 * d:] + r * hn)
        if need_cache:
            steps.append((h, r, z, n, hn))
        h = (1 - z) * n + z * h
    return h, steps


def _softmax(a, axis):
    a = a - a.max(axis=axis, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=axis, keepdims=True)


def forward(params, y_pre, y_post, mu=0.0, need_cache=True):
    """y_pre [B, N, T0], y_post [B, N, T1], standardized; row 0 of y_post only enters the loss.

    Returns (loss, post_mse, pre_mse, pred [B,T1], w [B,N0], lam [B,T0], cache)."""
    cfg = config_of(params)
    B, N, T0 = y_pre.shape
    d = params["U"].shape[0]
    x = features(y_pre, cfg["pairwise"])
    hT, steps = _gru_forward(params, x, need_cache)
    h = hT.reshape(B, N, d)

    if cfg["self_attn"]:
        Q, K, V = h @ params["Wq"], h @ params["Wk"], h @ params["Wv"]
        A = _softmax(np.einsum("bnd,bmd->bnm", Q, K) / np.sqrt(d), axis=2)
        z = h + np.einsum("bnm,bmd->bnd", A, V)
    else:
        Q = K = V = A = None
        z = h

    p = params["Cq"].shape[1]
    q = z[:, 0] @ params["Cq"]                         # [B, p]
    k = z[:, 1:] @ params["Ck"]                        # [B, N0, p]
    w = _softmax(np.einsum("bnp,bp->bn", k, q) / np.sqrt(p), axis=1)

    phi = time_features(y_pre, y_post)                 # [B, T0, 3]
    lam = _softmax(phi @ time_theta(params, y_post.shape[2]), axis=1)   # [B, T0]
    base = np.einsum("bnt,bt->bn", y_pre, lam)
    dev = y_post[:, 1:] - base[:, 1:, None]
    pred = base[:, :1] + np.einsum("bn,bnt->bt", w, dev)
    resid = pred - y_post[:, 0]
    # per-panel MSE over the panel's own T1, then the mean over panels (a batch shares T1,
    # so this equals the mean over all B*T1 terms, but it is written to make the
    # equal weight per panel explicit)
    loss_post = (resid ** 2).mean(axis=1).mean()

    pre_c = y_pre - y_pre.mean(axis=2, keepdims=True)
    resid_pre = np.einsum("bn,bnt->bt", w, pre_c[:, 1:]) - pre_c[:, 0]
    loss_pre = (resid_pre ** 2).mean()

    cache = None
    if need_cache:
        cache = dict(x=x, steps=steps, h=h, Q=Q, K=K, V=V, A=A, z=z, q=q, k=k, w=w,
                     phi=phi, lam=lam, base=base, dev=dev, resid=resid, pre_c=pre_c,
                     resid_pre=resid_pre)
    return loss_post + mu * loss_pre, loss_post, loss_pre, pred, w, lam, cache


# ----------------------------------------------------------------------------- backward

def backward(params, y_pre, y_post, cache, mu=0.0):
    cfg = config_of(params)
    B, N, T0 = y_pre.shape
    d = params["U"].shape[0]
    p = params["Cq"].shape[1]
    c = cache
    w, lam = c["w"], c["lam"]
    g = {key: np.zeros_like(v) for key, v in params.items()}

    # output layer
    dpred = 2 * c["resid"] / c["resid"].size
    dsum = dpred.sum(axis=1)
    dbase = np.zeros((B, N))
    dbase[:, 0] = dsum
    dbase[:, 1:] = -w * dsum[:, None]
    dw = np.einsum("bt,bnt->bn", dpred, c["dev"])
    if mu:
        dpre = 2 * mu * c["resid_pre"] / c["resid_pre"].size
        dw = dw + np.einsum("bt,bnt->bn", dpre, c["pre_c"][:, 1:])

    # time attention
    dlam = np.einsum("bn,bnt->bt", dbase, y_pre)
    dl = lam * (dlam - (lam * dlam).sum(axis=1, keepdims=True))
    g["theta"] = np.einsum("bt,btf->f", dl, c["phi"])
    if cfg["horizon"]:
        g["theta_b"] = np.log(y_post.shape[2]) * g["theta"]   # d theta_j / d b_j = log T1

    # unit cross-attention head
    dlog = w * (dw - (w * dw).sum(axis=1, keepdims=True)) / np.sqrt(p)
    dq = np.einsum("bn,bnp->bp", dlog, c["k"])
    dk = dlog[:, :, None] * c["q"][:, None, :]
    z = c["z"]
    g["Cq"] = z[:, 0].T @ dq
    g["Ck"] = np.einsum("bnd,bnp->dp", z[:, 1:], dk)
    dz = np.zeros_like(z)
    dz[:, 0] = dq @ params["Cq"].T
    dz[:, 1:] = dk @ params["Ck"].T

    # donor self-attention
    h = c["h"]
    if cfg["self_attn"]:
        A, Q, K, V = c["A"], c["Q"], c["K"], c["V"]
        dh = dz.copy()
        dA = np.einsum("bnd,bmd->bnm", dz, V)
        dV = np.einsum("bnm,bnd->bmd", A, dz)
        dS = A * (dA - (A * dA).sum(axis=2, keepdims=True)) / np.sqrt(d)
        dQ = np.einsum("bnm,bmd->bnd", dS, K)
        dK = np.einsum("bnm,bnd->bmd", dS, Q)
        g["Wq"] = np.einsum("bnd,bne->de", h, dQ)
        g["Wk"] = np.einsum("bnd,bne->de", h, dK)
        g["Wv"] = np.einsum("bnd,bne->de", h, dV)
        dh += dQ @ params["Wq"].T + dK @ params["Wk"].T + dV @ params["Wv"].T
    else:
        dh = dz
    dh = dh.reshape(B * N, d)

    # GRU (backprop through time)
    U = params["U"]
    for t in range(T0 - 1, -1, -1):
        h_prev, r, zg, n, hn = c["steps"][t]
        dn = dh * (1 - zg)
        dzg = dh * (h_prev - n)
        dan = dn * (1 - n ** 2)
        dhn = dan * r
        dar = dan * hn * r * (1 - r)
        daz = dzg * zg * (1 - zg)
        dgx = np.concatenate([dar, daz, dan], axis=1)
        dgh = np.concatenate([dar, daz, dhn], axis=1)
        g["W"] += c["x"][:, t].T @ dgx
        g["b"] += dgx.sum(axis=0)
        g["U"] += h_prev.T @ dgh
        g["bhn"] += dhn.sum(axis=0)
        dh = dh * zg + dgh @ U.T
    return g


# ----------------------------------------------------------------------------- optimizer

class Adam:
    def __init__(self, params, lr=3e-3, weight_decay=1e-4, betas=(0.9, 0.999), eps=1e-8):
        self.lr, self.wd, self.betas, self.eps, self.t = lr, weight_decay, betas, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        b1, b2 = self.betas
        for k in params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            if params[k].ndim == 2:  # decoupled weight decay on weight matrices only
                params[k] *= 1 - self.lr * self.wd
            params[k] = params[k] - self.lr * mhat / (np.sqrt(vhat) + self.eps)


# ----------------------------------------------------------------------------- train / predict

def predict(params, y_pre, y_post, batch=250):
    """Target's predicted untreated post path in original units, plus weights.

    Row 0 of y_post (the target's post outcomes) is never read."""
    preds, ws, lams = [], [], []
    for i in range(0, len(y_pre), batch):
        yp = y_pre[i:i + batch]
        yq = y_post[i:i + batch].copy()
        yq[:, 0] = 0.0
        zp, zq, m, s = standardize(yp, yq)
        _, _, _, pred, w, lam, _ = forward(params, zp, zq, need_cache=False)
        preds.append(pred * s[:, None] + m[:, None])
        ws.append(w)
        lams.append(lam)
    return np.concatenate(preds), np.concatenate(ws), np.concatenate(lams)


def _post_mse(params, groups):
    tot, n = 0.0, 0
    for zp, zq in groups:
        for i in range(0, len(zp), 250):
            l = forward(params, zp[i:i + 250], zq[i:i + 250], need_cache=False)[1]
            m = len(zp[i:i + 250])
            tot, n = tot + l * m, n + m
    return tot / n


def train(train_groups, val_groups, hidden=16, proj=16, pairwise=True, self_attn=True,
          horizon=False, mu=0.0, lr=3e-3, weight_decay=1e-4, batch=64, epochs=25, patience=5, seed=0,
          log=print):
    """Minibatch Adam with early stopping on validation post-period MSE.

    train_groups / val_groups: lists of simulate() dicts; panels within a group share
    (N0, T0, T1), and each minibatch is drawn from a single group. Groups smaller than a
    batch form one batch; otherwise a group is split into round(n / batch) batches."""
    rng = np.random.default_rng(seed + 1000)
    std = lambda d: standardize(d["y0_pre"], d["y0_post"])[:2]
    tr = [std(d) for d in train_groups]
    va = [std(d) for d in val_groups]
    params = init_params(hidden, proj, pairwise, self_attn, horizon, seed=seed)
    opt = Adam(params, lr=lr, weight_decay=weight_decay)
    best, best_params, bad, history = np.inf, None, 0, []
    for ep in range(epochs):
        if ep == int(0.6 * epochs):
            opt.lr = lr / 3
        jobs = [(gi, idx) for gi, (zp, _) in enumerate(tr)
                for idx in np.array_split(rng.permutation(len(zp)),
                                          max(1, int(round(len(zp) / batch))))]
        order = rng.permutation(len(jobs))
        run = 0.0
        for j in order:
            gi, idx = jobs[j]
            zp, zq = tr[gi][0][idx], tr[gi][1][idx]
            _, lp, _, _, _, _, cache = forward(params, zp, zq, mu)
            grads = backward(params, zp, zq, cache, mu)
            gn = np.sqrt(sum((gr ** 2).sum() for gr in grads.values()))
            if gn > 5.0:
                grads = {k: gr * 5.0 / gn for k, gr in grads.items()}
            opt.step(params, grads)
            run += lp
        tr_loss = run / len(jobs)
        va_loss = _post_mse(params, va)
        history.append((ep + 1, float(tr_loss), float(va_loss)))
        log(f"  epoch {ep + 1:2d}  train post-MSE {tr_loss:.4f}  val post-MSE {va_loss:.4f}"
            f"  theta {np.round(params['theta'], 3).tolist()}"
            + (f"  theta_b {np.round(params['theta_b'], 3).tolist()}" if horizon else ""))
        if va_loss < best - 1e-5:
            best, bad = va_loss, 0
            best_params = {k: v.copy() for k, v in params.items()}
        else:
            bad += 1
            if bad >= patience:
                break
    return best_params, history


# ----------------------------------------------------------------------------- checks

def grad_check(seed=0, pairwise=True, self_attn=True, horizon=False, t1=4, mu=0.7):
    """Max relative error between analytic and central finite-difference gradients.

    Returns (worst over all parameters, {parameter: relative error})."""
    rng = np.random.default_rng(seed)
    y_pre, y_post = rng.normal(size=(3, 6, 7)), rng.normal(size=(3, 6, t1))
    params = init_params(hidden=5, proj=4, pairwise=pairwise, self_attn=self_attn,
                         horizon=horizon, seed=seed)
    for k in params:
        params[k] = params[k] + 0.3 * rng.normal(size=params[k].shape)
    cache = forward(params, y_pre, y_post, mu)[-1]
    grads = backward(params, y_pre, y_post, cache, mu)
    worst, per = 0.0, {}
    for k, v in params.items():
        flat = v.reshape(-1)
        num = np.zeros_like(flat)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + 1e-6
            lp = forward(params, y_pre, y_post, mu, need_cache=False)[0]
            flat[i] = old - 1e-6
            lm = forward(params, y_pre, y_post, mu, need_cache=False)[0]
            flat[i] = old
            num[i] = (lp - lm) / 2e-6
        rel = np.abs(num - grads[k].reshape(-1)).max() / (np.abs(num).max() + 1e-12)
        per[k] = float(rel)
        worst = max(worst, rel)
    return worst, per


if __name__ == "__main__":
    import json, os
    from config import RESULTS
    rows = []
    for hz in (False, True):
        for t1 in (4, 9):
            for pw in (False, True):
                for sa in (False, True):
                    worst, per = grad_check(pairwise=pw, self_attn=sa, horizon=hz, t1=t1)
                    extra = ""
                    if hz:
                        extra = (f"   theta (a) {per['theta']:.2e}"
                                 f"   theta_b (b) {per['theta_b']:.2e}")
                    print(f"horizon={hz!s:5} T1={t1}  pairwise={pw!s:5} self_attn={sa!s:5}"
                          f"  max rel grad error: {worst:.2e}{extra}")
                    rows.append({"horizon": hz, "t1": t1, "pairwise": pw, "self_attn": sa,
                                 "max_rel_error": worst, "per_param": per})
    os.makedirs(RESULTS, exist_ok=True)
    json.dump({"checks": rows, "max_rel_error": max(r["max_rel_error"] for r in rows)},
              open(f"{RESULTS}/gradcheck.json", "w"), indent=1)
