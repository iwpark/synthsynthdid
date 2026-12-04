"""Simulated panels for SynthSynthDiD.

Each panel has one target ("treated") unit and N0 donor units observed for
T0 pre-treatment and T1 post-treatment periods. Untreated outcomes follow a
latent factor model in the spirit of Arkhangelsky et al. (2021):

    L_it   = alpha_i + beta_t + gamma_i' f_t
    Y_it(0) = g(L_it) + eps_it

where eps is AR(1) noise and g is the identity (linear regimes) or a
saturating link (nonlinear regime). The treated unit is selected with
probability increasing in its loading on the first (trending) factor, so
plain difference-in-differences is biased. A known constant effect tau is
added to the treated unit's post-period outcomes.

Everything is batched: arrays have a leading panel dimension B.
"""
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class Regime:
    name: str = "standard"
    n_donors: int = 38      # Prop 99 has 38 control states
    t_pre: int = 19         # 1970-1988
    t_post: int = 12        # 1989-2000
    rank: int = 3           # number of latent factors
    noise_sd: float = 0.5   # stationary sd of the AR(1) noise
    noise_ar: float = 0.3   # AR(1) coefficient of the noise
    drift: float = 0.08     # per-period drift of factor 1
    factor_sd: float = 0.15  # innovation sd of the factor random walks
    select: float = 1.0     # strength of selection on the factor-1 loading
    link: str = "linear"    # "linear" or "tanh"
    link_scale: float = 2.0  # saturation level of the tanh link

    def to_dict(self):
        return asdict(self)


def simulate(regime: Regime, n_panels: int, seed: int):
    """Return a dict of arrays for n_panels panels.

    y0_pre   [B, N0+1, T0]  untreated outcomes, pre-period (unit 0 = target)
    y0_post  [B, N0+1, T1]  untreated outcomes, post-period
    tau      [B]            true treatment effect on the target
    y_post_obs_target [B, T1]  observed target post outcomes = y0 + tau
    """
    rng = np.random.default_rng(seed)
    B, N, T0, T1, r = n_panels, regime.n_donors + 1, regime.t_pre, regime.t_post, regime.rank
    T = T0 + T1
    pool = 2 * N  # draw a pool of units, then select the treated one from it

    alpha = rng.normal(0.0, 1.0, size=(B, pool))
    gamma = rng.normal(0.0, 1.0, size=(B, pool, r))

    # factors: random walks; factor 1 has a deterministic positive drift
    drift = rng.normal(0.0, 0.03, size=(B, 1, r))
    drift[:, :, 0] = regime.drift
    f = np.cumsum(drift + rng.normal(0.0, regime.factor_sd, size=(B, T, r)), axis=1)
    beta = np.cumsum(rng.normal(0.0, 0.1, size=(B, T)), axis=1)

    # selection: treated unit drawn with prob proportional to exp(select * gamma_1)
    logits = regime.select * gamma[:, :, 0]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    u = rng.random(size=(B, 1))
    treated = (p.cumsum(axis=1) < u).sum(axis=1).clip(max=pool - 1)

    # donors: N0 units drawn uniformly from the remaining pool
    order = np.argsort(rng.random(size=(B, pool)), axis=1)
    idx = np.empty((B, N), dtype=int)
    for b in range(B):
        rest = order[b][order[b] != treated[b]][: N - 1]
        idx[b, 0] = treated[b]
        idx[b, 1:] = rest
    rows = np.arange(B)[:, None]
    alpha, gamma = alpha[rows, idx], gamma[rows, idx]

    L = alpha[:, :, None] + beta[:, None, :] + np.einsum("bnr,btr->bnt", gamma, f)
    if regime.link == "tanh":
        c = regime.link_scale
        L = c * np.tanh(L / c)
    elif regime.link != "linear":
        raise ValueError(regime.link)

    # stationary AR(1) noise
    rho, sd = regime.noise_ar, regime.noise_sd
    innov = rng.normal(0.0, sd * np.sqrt(1 - rho ** 2), size=(B, N, T))
    eps = np.empty_like(innov)
    eps[:, :, 0] = rng.normal(0.0, sd, size=(B, N))
    for t in range(1, T):
        eps[:, :, t] = rho * eps[:, :, t - 1] + innov[:, :, t]

    y0 = L + eps
    tau = rng.normal(-1.0, 0.5, size=B)
    return {
        "y0_pre": y0[:, :, :T0],
        "y0_post": y0[:, :, T0:],
        "tau": tau,
        "y_post_obs_target": y0[:, 0, T0:] + tau[:, None],
    }


REGIMES = {
    "standard": Regime(name="standard"),
    "high_noise": Regime(name="high_noise", noise_sd=1.0),
    "nonlinear": Regime(name="nonlinear", link="tanh"),
    "short_pre": Regime(name="short_pre", t_pre=8),
}
