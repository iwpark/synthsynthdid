"""Neural SDID prototype in NumPy with hand-derived gradients.

Model (per panel, unit 0 = target, units 1..N0 = donors):
    e_k   = normalize(P' GRU(x_k))            fingerprint of unit k's pre-period history
    w_k   = softmax_k(-||e_0 - e_k||^2 / tau)  unit weights over donors
    lam   = softmax(eta)                       time weights over pre-periods
    b_k   = sum_s lam_s Y_ks                   pre-period baseline
    Yhat_t = b_0 + sum_k w_k (Y_kt - b_k)      predicted untreated outcome, t > T0

Loss: post-period MSE on the target's untreated outcome, plus mu times a
pre-period fit term (demeaned target pre-path vs. weighted donor pre-paths).

The model is small and fully specified, so it is implemented directly in NumPy with
hand-derived gradients, which was simple to write and runs on our own machines without a
GPU. neural_sdid_torch.py is an unexecuted PyTorch port of the same model.
"""
import numpy as np


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def features(y_pre):
    """[B, N, T0] standardized outcomes -> [B*N, T0, 2] (level, first difference)."""
    B, N, T0 = y_pre.shape
    diff = np.concatenate([np.zeros((B, N, 1)), np.diff(y_pre, axis=2)], axis=2)
    return np.stack([y_pre, diff], axis=-1).reshape(B * N, T0, 2)


def standardize(y_pre, y_post):
    """Standardize a panel with pre-period statistics only (no post-period leakage)."""
    mu = y_pre.mean(axis=(1, 2), keepdims=True)
    sd = y_pre.std(axis=(1, 2), keepdims=True) + 1e-8
    return (y_pre - mu) / sd, (y_post - mu) / sd, mu[:, 0, 0], sd[:, 0, 0]


def init_params(t_pre, hidden=16, proj=8, in_dim=2, seed=0):
    rng = np.random.default_rng(seed)
    s = 1.0 / np.sqrt(hidden)
    return {
        "W": rng.uniform(-s, s, size=(in_dim, 3 * hidden)),
        "U": rng.uniform(-s, s, size=(hidden, 3 * hidden)),
        "b": np.zeros(3 * hidden),
        "bhn": np.zeros(hidden),
        "P": rng.uniform(-s, s, size=(hidden, proj)),
        "log_tau": np.array([np.log(0.5)]),
        "eta": np.zeros(t_pre),
    }


def forward(params, y_pre, y_post, mu=0.0, need_cache=True):
    """y_pre [B, N, T0], y_post [B, N, T1] (standardized). Returns loss terms, pred, cache."""
    B, N, T0 = y_pre.shape
    d = params["U"].shape[0]
    x = features(y_pre)
    h = np.zeros((B * N, d))
    steps = []
    for t in range(T0):
        gx = x[:, t] @ params["W"] + params["b"]
        gh = h @ params["U"]
        r = sigmoid(gx[:, :d] + gh[:, :d])
        z = sigmoid(gx[:, d:2 * d] + gh[:, d:2 * d])
        hn = gh[:, 2 * d:] + params["bhn"]
        n = np.tanh(gx[:, 2 * d:] + r * hn)
        h_new = (1 - z) * n + z * h
        if need_cache:
            steps.append((h, r, z, n, hn))
        h = h_new
    q = h @ params["P"]
    qn = np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
    e = (q / qn).reshape(B, N, -1)
    diff = e[:, :1] - e[:, 1:]                       # [B, N0, p]
    d2 = (diff ** 2).sum(axis=2)
    inv_tau = float(np.exp(-params["log_tau"][0]))
    logits = -d2 * inv_tau
    logits = logits - logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    lam = np.exp(params["eta"] - params["eta"].max())
    lam /= lam.sum()
    base = y_pre @ lam                                # [B, N]
    dev = y_post[:, 1:] - base[:, 1:, None]           # [B, N0, T1]
    pred = base[:, :1] + np.einsum("bn,bnt->bt", w, dev)
    resid = pred - y_post[:, 0]
    loss_post = (resid ** 2).mean()
    pre_c = y_pre - y_pre.mean(axis=2, keepdims=True)
    resid_pre = np.einsum("bn,bnt->bt", w, pre_c[:, 1:]) - pre_c[:, 0]
    loss_pre = (resid_pre ** 2).mean()
    cache = dict(x=x, steps=steps, h=h, q=q, qn=qn, e=e, diff=diff, d2=d2, w=w, lam=lam,
                 base=base, dev=dev, resid=resid, pre_c=pre_c, resid_pre=resid_pre,
                 inv_tau=inv_tau) if need_cache else None
    return loss_post + mu * loss_pre, loss_post, loss_pre, pred, w, cache


def backward(params, y_pre, y_post, cache, mu=0.0):
    B, N, T0 = y_pre.shape
    d = params["U"].shape[0]
    c = cache
    w, lam = c["w"], c["lam"]
    grads = {k: np.zeros_like(v) for k, v in params.items()}

    dpred = 2 * c["resid"] / c["resid"].size                         # [B, T1]
    dsum = dpred.sum(axis=1)
    dbase = np.zeros((B, N))
    dbase[:, 0] = dsum
    dbase[:, 1:] = -w * dsum[:, None]
    dw = np.einsum("bt,bnt->bn", dpred, c["dev"])
    if mu:
        dpre = 2 * mu * c["resid_pre"] / c["resid_pre"].size
        dw = dw + np.einsum("bt,bnt->bn", dpre, c["pre_c"][:, 1:])

    dlam = np.einsum("bn,bnt->t", dbase, y_pre)
    grads["eta"] = lam * (dlam - (lam * dlam).sum())

    dlogits = w * (dw - (w * dw).sum(axis=1, keepdims=True))
    grads["log_tau"] = np.array([(dlogits * c["d2"] * c["inv_tau"]).sum()])
    dd2 = -dlogits * c["inv_tau"]
    de = np.zeros_like(c["e"])
    g = 2 * dd2[:, :, None] * c["diff"]
    de[:, 0] = g.sum(axis=1)
    de[:, 1:] = -g
    de = de.reshape(B * N, -1)
    e = c["e"].reshape(B * N, -1)
    dq = (de - e * (e * de).sum(axis=1, keepdims=True)) / c["qn"]
    grads["P"] = c["h"].T @ dq
    dh = dq @ params["P"].T

    U = params["U"]
    for t in range(T0 - 1, -1, -1):
        h_prev, r, z, n, hn = c["steps"][t]
        dn = dh * (1 - z)
        dz = dh * (h_prev - n)
        dan = dn * (1 - n ** 2)
        dhn = dan * r
        dar = dan * hn * r * (1 - r)
        daz = dz * z * (1 - z)
        dgx = np.concatenate([dar, daz, dan], axis=1)
        dgh = np.concatenate([dar, daz, dhn], axis=1)
        grads["W"] += c["x"][:, t].T @ dgx
        grads["b"] += dgx.sum(axis=0)
        grads["U"] += h_prev.T @ dgh
        grads["bhn"] += dhn.sum(axis=0)
        dh = dh * z + dgh @ U.T
    return grads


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
            if k in ("W", "U", "P"):  # decoupled weight decay on weight matrices only
                params[k] *= 1 - self.lr * self.wd
            params[k] = params[k] - self.lr * mhat / (np.sqrt(vhat) + self.eps)


def predict(params, y_pre, y_post, batch=500):
    """Predicted untreated post-period path of the target, in original units."""
    preds, weights = [], []
    for i in range(0, len(y_pre), batch):
        zp, zq, m, s = standardize(y_pre[i:i + batch], y_post[i:i + batch])
        _, _, _, pred, w, _ = forward(params, zp, zq, need_cache=False)
        preds.append(pred * s[:, None] + m[:, None])
        weights.append(w)
    return np.concatenate(preds), np.concatenate(weights)


def train(train_data, val_data, hidden=16, proj=8, mu=0.0, lr=3e-3, weight_decay=1e-4,
          batch=64, epochs=30, patience=5, seed=0, log=print):
    """Minibatch Adam with early stopping on validation post-period MSE."""
    rng = np.random.default_rng(seed + 1000)
    tr_pre, tr_post, _, _ = standardize(train_data["y0_pre"], train_data["y0_post"])
    va_pre, va_post, _, _ = standardize(val_data["y0_pre"], val_data["y0_post"])
    params = init_params(tr_pre.shape[2], hidden, proj, seed=seed)
    opt = Adam(params, lr=lr, weight_decay=weight_decay)
    best, best_params, bad, history = np.inf, None, 0, []
    n = len(tr_pre)
    for ep in range(epochs):
        if ep == int(0.6 * epochs):
            opt.lr = lr / 3
        perm = rng.permutation(n)
        run = 0.0
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            loss, lp, _, _, _, cache = forward(params, tr_pre[idx], tr_post[idx], mu)
            grads = backward(params, tr_pre[idx], tr_post[idx], cache, mu)
            gn = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
            if gn > 5.0:
                grads = {k: g * 5.0 / gn for k, g in grads.items()}
            opt.step(params, grads)
            run += lp
        tr_loss = run / (n // batch)
        va_loss = np.mean([forward(params, va_pre[i:i + 500], va_post[i:i + 500],
                                   need_cache=False)[1]
                           for i in range(0, len(va_pre), 500)])
        history.append((ep + 1, float(tr_loss), float(va_loss)))
        log(f"  epoch {ep + 1:2d}  train post-MSE {tr_loss:.4f}  val post-MSE {va_loss:.4f}"
            f"  tau {np.exp(params['log_tau'][0]):.3f}")
        if va_loss < best - 1e-5:
            best, bad = va_loss, 0
            best_params = {k: v.copy() for k, v in params.items()}
        else:
            bad += 1
            if bad >= patience:
                break
    return best_params, history


def grad_check(seed=0):
    """Compare analytic gradients with central finite differences."""
    rng = np.random.default_rng(seed)
    y_pre, y_post = rng.normal(size=(3, 6, 7)), rng.normal(size=(3, 6, 4))
    params = init_params(7, hidden=5, proj=4, seed=seed)
    for k in params:
        params[k] = params[k] + 0.3 * rng.normal(size=params[k].shape)
    mu = 0.7
    _, _, _, _, _, cache = forward(params, y_pre, y_post, mu)
    grads = backward(params, y_pre, y_post, cache, mu)
    worst = 0.0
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
        worst = max(worst, rel)
    return worst


if __name__ == "__main__":
    print("max relative gradient error:", grad_check())
