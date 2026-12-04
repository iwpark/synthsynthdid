"""Baselines: difference-in-differences, synthetic control, synthetic DiD.

All estimators are batched over panels and return the predicted *untreated*
post-period path of the target, yhat [B, T1]. The ATT estimate is then
mean_t(observed target post - yhat).

Inputs
    y_pre   [B, N0+1, T0]  pre-period outcomes, unit 0 = target
    y_post  [B, N0+1, T1]  post-period outcomes; row 0 is never read
"""
import numpy as np


def project_simplex(v):
    """Euclidean projection of each row of v [B, n] onto the probability simplex."""
    n = v.shape[1]
    u = -np.sort(-v, axis=1)
    css = np.cumsum(u, axis=1) - 1.0
    k = np.arange(1, n + 1)
    cond = u - css / k > 0
    rho = cond.sum(axis=1) - 1
    theta = css[np.arange(v.shape[0]), rho] / (rho + 1)
    return np.maximum(v - theta[:, None], 0.0)


def simplex_least_squares(A, b, ridge=0.0, iters=3000):
    """min_x (1/m)||A x - b||^2 + ridge ||x||^2  s.t. x in simplex (batched FISTA).

    A [B, m, n], b [B, m], ridge scalar or [B].
    """
    B, m, n = A.shape
    ridge = np.broadcast_to(np.asarray(ridge, dtype=float), (B,))
    G = np.einsum("bmi,bmj->bij", A, A) / m
    G[:, np.arange(n), np.arange(n)] += ridge[:, None]
    c = np.einsum("bmi,bm->bi", A, b) / m
    lip = np.linalg.eigvalsh(G)[:, -1] + 1e-12
    step = (1.0 / lip)[:, None]
    x = np.full((B, n), 1.0 / n)
    z, t = x.copy(), 1.0
    for _ in range(iters):
        grad = np.einsum("bij,bj->bi", G, z) - c
        x_new = project_simplex(z - step * grad)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = x_new + ((t - 1) / t_new) * (x_new - x)
        x, t = x_new, t_new
    return x


def did(y_pre, y_post):
    co_pre, co_post = y_pre[:, 1:], y_post[:, 1:]
    base_t = y_pre[:, 0].mean(axis=1)
    base_c = co_pre.mean(axis=(1, 2))
    return base_t[:, None] + co_post.mean(axis=1) - base_c[:, None]


def sc_weights(y_pre, iters=3000):
    A = np.swapaxes(y_pre[:, 1:], 1, 2)  # [B, T0, N0]
    return simplex_least_squares(A, y_pre[:, 0], iters=iters)


def synthetic_control(y_pre, y_post, iters=3000):
    """Abadie et al. (2010) with pre-period outcomes as the only predictors."""
    w = sc_weights(y_pre, iters)
    return np.einsum("bn,bnt->bt", w, y_post[:, 1:]), w


def sdid_weights(y_pre, y_post, iters=3000):
    """Unit and time weights of Arkhangelsky et al. (2021), Algorithm 1."""
    co_pre, co_post = y_pre[:, 1:], y_post[:, 1:]
    T1 = y_post.shape[2]
    # noise level: sd of first differences of control pre-period outcomes
    sigma = np.diff(co_pre, axis=2).reshape(len(y_pre), -1).std(axis=1, ddof=1)
    zeta = (1 * T1) ** 0.25 * sigma  # N_tr = 1

    # unit weights: rows = pre-periods, intercept handled by centring over time
    A = np.swapaxes(co_pre, 1, 2)
    A = A - A.mean(axis=1, keepdims=True)
    b = y_pre[:, 0] - y_pre[:, 0].mean(axis=1, keepdims=True)
    omega = simplex_least_squares(A, b, ridge=zeta ** 2, iters=iters)

    # time weights: rows = control units, intercept handled by centring over units
    Bm = co_pre - co_pre.mean(axis=1, keepdims=True)
    c = co_post.mean(axis=2)
    c = c - c.mean(axis=1, keepdims=True)
    lam = simplex_least_squares(Bm, c, ridge=(1e-6 * sigma) ** 2, iters=iters)
    return omega, lam


def weighted_did_path(y_pre, y_post, omega, lam):
    """SDID-form counterfactual: b_i + sum_k w_k (Y_kt - b_k), b = lam-weighted pre mean."""
    base = np.einsum("bnt,bt->bn", y_pre, lam)
    donors = np.einsum("bn,bnt->bt", omega, y_post[:, 1:])
    return base[:, :1] + donors - np.einsum("bn,bn->b", omega, base[:, 1:])[:, None]


def sdid(y_pre, y_post, iters=3000):
    omega, lam = sdid_weights(y_pre, y_post, iters)
    return weighted_did_path(y_pre, y_post, omega, lam), omega, lam


def metrics(yhat, y0_post_target):
    """ATT RMSE, ATT bias, and counterfactual-path RMSE across panels.

    With an additive effect, tau_hat - tau = mean_t(y0 - yhat).
    """
    err = y0_post_target - yhat
    att_err = err.mean(axis=1)
    return {
        "att_rmse": float(np.sqrt((att_err ** 2).mean())),
        "att_bias": float(att_err.mean()),
        "path_rmse": float(np.sqrt((err ** 2).mean())),
        "att_rmse_se": float(np.std(att_err ** 2, ddof=1) / np.sqrt(len(att_err))
                             / (2 * np.sqrt((att_err ** 2).mean()))),
    }


def augmented_sc(y_pre, y_post, iters=3000, n_lambda=13, fixed_effects=True):
    """Ridge-augmented synthetic control (Ben-Michael, Feller & Rothstein 2021).

    With unit fixed effects: every unit is demeaned by its own pre-period mean, SC weights
    w are fit on the demeaned pre-period, and a ridge outcome model of the donors'
    demeaned post outcomes on their demeaned pre-period paths corrects SC's remaining
    pre-period imbalance:
        yhat_t = ybar_0 + sum_k w_k ytil_kt + (xtil_0 - sum_k w_k xtil_k)' eta_t
    The ridge penalty is chosen per panel by leave-one-donor-out cross-validation
    (closed form via the SVD), from a grid scaled to the panel's own pre-period variance.
    fixed_effects=False skips the demeaning (augsynth's default setting).
    Returns (yhat [B, T1], w [B, N0]).
    """
    B, N, T0 = y_pre.shape
    m = y_pre.mean(axis=2, keepdims=True)
    if not fixed_effects:                                # augsynth's default: no unit FE
        m = np.zeros_like(m)
    xt, yt = y_pre - m, y_post - m                       # demeaned outcomes
    co_x, co_y = xt[:, 1:], yt[:, 1:]                    # [B,N0,T0], [B,N0,T1]
    w = simplex_least_squares(np.swapaxes(co_x, 1, 2), xt[:, 0], iters=iters)

    # ridge with an intercept, fit across donors: centre over donors
    xm, ym = co_x.mean(axis=1, keepdims=True), co_y.mean(axis=1, keepdims=True)
    Xc, Yc = co_x - xm, co_y - ym
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)    # Xc = U diag(s) Vt
    scale = (s ** 2).mean(axis=1)                          # [B]
    grid = np.logspace(-3, 3, n_lambda)
    UtY = np.einsum("bnk,bnt->bkt", U, Yc)
    best_err = np.full(B, np.inf)
    best_lam = np.zeros(B)
    for g in grid:
        lam = g * scale[:, None]
        shrink = s ** 2 / (s ** 2 + lam)                   # [B,k]
        fit = np.einsum("bnk,bk,bkt->bnt", U, shrink, UtY)
        h = np.einsum("bnk,bk->bn", U ** 2, shrink) + 1.0 / (N - 1)   # + intercept leverage
        loo = ((Yc - fit) / (1 - h)[:, :, None]) ** 2
        err = loo.mean(axis=(1, 2))
        better = err < best_err
        best_err[better], best_lam[better] = err[better], g * scale[better]
    coef = s / (s ** 2 + best_lam[:, None])                 # eta = V diag(s/(s^2+lam)) U'Y
    eta = np.einsum("bkT,bk,bkt->bTt", Vt, coef, UtY)        # [B, T0, T1]
    imbalance = xt[:, 0] - np.einsum("bn,bnt->bt", w, co_x)   # [B, T0]
    yhat = (m[:, 0] + np.einsum("bn,bnt->bt", w, co_y)
            + np.einsum("bT,bTt->bt", imbalance, eta))
    return yhat, w
