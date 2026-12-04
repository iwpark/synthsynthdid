"""Figures for the final report, from the JSON files in results_t1/ (config.RESULTS). Usage: python make_figures.py"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from config import RESULTS, FIGURES
from methods import MAIN, MAIN_PREFIX

OUT = FIGURES
# Categorical slots, validated in legend order DiD, SC, SDID, ASCM, SyncTwin, ours
# (adjacent CVD dE >= 11.8, normal-vision >= 23.8);
# the milestone model is a neutral gray reference, not a categorical hue.
# Light hues below 3:1 contrast are always paired with a legend/direct label and a line style.
STYLE = {
    MAIN:                   dict(color="#257de0", ls="-",  marker="o", label="Attn-SDID (ours)"),
    "SDID":                 dict(color="#f47230", ls="--", marker="s", label="SDID"),
    "SC":                   dict(color="#00b894", ls="-.", marker="^", label="SC"),
    "Milestone (GRU-dist)": dict(color="#8c8c8c", ls=":",  marker="D", label="GRU-distance baseline"),
    "DiD":                  dict(color="#f2a600", ls=(0, (1, 1)), marker="v", label="DiD"),
    "ASCM":                 dict(color="#6a4ce2", ls=(0, (4, 1, 1, 1)), marker="P", label="Augmented SC"),
    "SyncTwin":             dict(color="#008a17", ls=(0, (6, 2)), marker="X", label="SyncTwin"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "lines.markersize": 3.5, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def load(name):
    return json.load(open(f"{RESULTS}/{name}.json"))


def fig_prop99():
    r = load("prop99")
    years = np.array(r["years"])
    t0 = int((years < 1989).sum())
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.05), gridspec_kw={"width_ratios": [1.35, 1, 1]})

    a = ax[0]
    a.plot(years, r["california"], color=INK, lw=1.8, label="California")
    for m in ["SC", "SDID", "ASCM", MAIN]:
        st = STYLE[m]
        cf = r["methods"][m]["counterfactual"]
        a.plot(years[t0:], cf, color=st["color"], ls=st["ls"], label=st["label"])
    a.axvline(1988.5, color=INK2, lw=0.8)
    a.text(1989.2, 131, "Prop 99", ha="left", va="top", color=INK2, fontsize=6.8)
    a.set_xlabel("Year")
    a.set_ylabel("Packs per capita")
    a.set_title("(a) California and predicted untreated paths")
    a.set_ylim(25, 135)
    a.legend(loc="lower left", frameon=False, handlelength=1.8, borderaxespad=0.2)

    a = ax[1]
    states = r["states"][1:]
    w_sd, w_nn = np.array(r["weights"]["SDID"]), np.array(r["weights"][MAIN])
    a.scatter(w_sd, w_nn, s=12, color=STYLE[MAIN]["color"], edgecolor="white", linewidth=0.5,
              zorder=3)
    lim = max(w_sd.max(), w_nn.max()) * 1.12
    a.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls="--", zorder=1)
    # label the two largest SDID donors and the three largest Attn-SDID donors
    offsets = {"Nevada": (0, 6, "center"), "New Hampshire": (-5, 1, "right"),
               "Colorado": (5, -2, "left"), "Montana": (2, 6, "center"),
               "Idaho": (-5, -1, "right")}
    for st_name, (dx, dy, ha) in offsets.items():
        i = states.index(st_name)
        a.annotate(st_name, (w_sd[i], w_nn[i]), xytext=(dx, dy), textcoords="offset points",
                   fontsize=6.2, color=INK, ha=ha, va="center")
    a.set_xlim(-0.005, lim)
    a.set_ylim(-0.005, lim)
    a.set_xlabel("SDID unit weight")
    a.set_ylabel("Attn-SDID unit weight")
    a.set_title("(b) Donor weights (38 states)")

    a = ax[2]
    pre_years = years[:t0]
    for m, key in [("SDID", "SDID_lambda"), (MAIN, MAIN + "_lambda")]:
        st = STYLE[m]
        a.plot(pre_years, r["weights"][key], color=st["color"], ls=st["ls"], marker=st["marker"],
               markersize=3, label=st["label"])
    a.set_xlabel("Pre-treatment year")
    a.set_ylabel("Time weight $\\lambda_s$")
    a.set_title("(c) Time weights")
    a.legend(loc="upper left", frameon=False)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(f"{OUT}/prop99.pdf")
    plt.close(fig)


def fig_uncertainty_speed():
    cov = load("coverage")["results"]
    spd = load("speed")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.0), gridspec_kw={"width_ratios": [1.5, 1]})

    a = ax[0]
    methods = ["DiD", "SC", "SDID", "ASCM", "SyncTwin", MAIN]
    regimes = list(cov.keys())
    x = np.arange(len(regimes))
    width = 0.13
    for i, m in enumerate(methods):
        st = STYLE[m]
        vals = [cov[g][m]["coverage"] for g in regimes]
        pos = x + (i - 2.5) * width
        a.plot(pos, vals, ls="none", marker=st["marker"], markersize=5, color=st["color"],
               markeredgecolor="white", markeredgewidth=0.6, label=st["label"], zorder=3)
    a.axhline(0.95, color=INK, lw=0.9, ls="--", zorder=2)
    a.text(x[0] - 0.4, 0.953, "nominal 95%", ha="left", va="bottom", fontsize=6.5, color=INK)
    a.set_xticks(x, [g.replace("_", " ") for g in regimes])
    a.set_xlim(x[0] - 0.45, x[-1] + 0.45)
    a.set_ylim(0.78, 0.98)
    a.set_ylabel("Coverage of 95% placebo CI")
    a.set_title("(a) Interval coverage, %d panels per regime" % load("coverage")["n_panels"])
    a.legend(ncol=3, loc="lower center", frameon=False, fontsize=6.0, handletextpad=0.2,
             columnspacing=0.8, bbox_to_anchor=(0.5, -0.03))
    a.grid(axis="x", visible=False)

    a = ax[1]
    n0s = sorted(int(k) for k in spd["donors"])
    for m in ["SC", "SDID", "ASCM", "SyncTwin", "Attn-SDID"]:
        key = MAIN if m == "Attn-SDID" else m
        st = STYLE[key]
        a.plot(n0s, [spd["donors"][str(n)][m] * 1e3 for n in n0s], color=st["color"], ls=st["ls"],
               marker=st["marker"], label=st["label"])
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks(n0s, [str(n) for n in n0s])
    a.minorticks_off()
    a.set_ylim(4e-2, 3e4)
    a.set_xlabel("Donor-pool size $N_0$")
    a.set_ylabel("ms per panel (1 CPU thread)")
    a.set_title("(b) Time to estimate one panel")
    a.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.0, columnspacing=0.8,
             handlelength=2.4)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(f"{OUT}/uncertainty_speed.pdf")
    plt.close(fig)


def fig_sweeps():
    """Effect RMSE relative to SDID (<1 = better than SDID) along four simulation axes.

    DiD, SC and SyncTwin are 1.1-5x worse than SDID everywhere and would flatten the plot."""
    sw = load("sweeps")["sweeps"]
    labels = {"noise_sd": "Noise s.d.", "select": "Selection strength",
              "t_pre": "Pre-periods $T_0$", "n_donors": "Donors $N_0$"}
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.85), sharey=True)
    for a, (axis, rows) in zip(ax, sw.items()):
        xs = [float(v) for v in rows]
        a.axhline(1.0, color=STYLE["SDID"]["color"], ls=STYLE["SDID"]["ls"], lw=1.2,
                  label="SDID (= 1)")
        for m in ["ASCM", MAIN]:
            st = STYLE[m]
            pts = [(x, rows[v][m]["att_rmse"] / rows[v]["SDID"]["att_rmse"])
                   for x, v in zip(xs, rows) if m in rows[v]]
            a.plot(*zip(*pts), color=st["color"], ls=st["ls"] if len(pts) > 1 else "none",
                   marker=st["marker"], label=st["label"])
        a.set_xlabel(labels[axis])
        a.set_xticks(xs, [f"{x:g}" for x in xs])
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Effect RMSE / SDID")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(f"{OUT}/sweeps.pdf")
    plt.close(fig)


def fig_training():
    """Training curves of the main model (3 seeds)."""
    fig, a = plt.subplots(1, 1, figsize=(3.4, 1.9))
    for i, p in enumerate(sorted(glob.glob(f"runs/{MAIN_PREFIX}_seed*.json"))):
        h = np.array(json.load(open(p))["history"])
        a.plot(h[:, 0], h[:, 1], color=STYLE[MAIN]["color"], alpha=0.45 + 0.25 * i, lw=1.0,
               label="train" if i == 0 else None)
        a.plot(h[:, 0], h[:, 2], color=STYLE["SDID"]["color"], ls="--", alpha=0.45 + 0.25 * i,
               lw=1.0, label="validation" if i == 0 else None)
    a.set_title("Attn-SDID")
    a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    a.set_xlabel("Epoch")
    a.set_ylabel("Post-period MSE (std. units)")
    a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/training.pdf")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in [fig_prop99, fig_uncertainty_speed, fig_sweeps, fig_training]:
        try:
            f()
            print("wrote", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, "-", e)
