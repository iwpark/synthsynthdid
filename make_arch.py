"""Architecture schematic for the report (figures_t1/arch.pdf). Usage: python make_arch.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, INK2 = "#191919", "#666666"
BLUE_FILL, GRAY_FILL, ORANGE_FILL = "#e3efff", "#f2f2f2", "#fde9dd"
plt.rcParams.update({"font.size": 6.6, "pdf.fonttype": 42})

fig, ax = plt.subplots(figsize=(7.0, 1.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 21)
ax.axis("off")


def box(x, y, w, h, text, fill, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=fill, ec=INK2, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 color=INK2, lw=0.8, shrinkA=0, shrinkB=0))


box(0.3, 5.5, 15, 12, "Input panel\ntarget + $N_0$ donors\n(pre-period paths;\ndonors' post paths)", GRAY_FILL)
box(19, 11.5, 15, 8, "Shared GRU\n(level, $\\Delta$, gap\nto target, $\\Delta$gap)", BLUE_FILL)
box(38.5, 11.5, 13, 8, "Donor\nself-attention", BLUE_FILL)
box(56, 11.5, 15.5, 8, "Cross-attention\nfrom target $\\rightarrow$\nunit weights $w$", BLUE_FILL)
box(19, 0.8, 52.5, 7.5, "Time attention over pre-periods: recency $r_s$ and\nsimilarity to post-period $D_s$ $\\rightarrow$ time weights $\\lambda$", BLUE_FILL)
box(76, 5.5, 23.5, 12, "SDID form (Eq. 1)\n$\\hat Y_{0t} = b_0 + \\sum_k w_k (Y_{kt} - b_k)$\n$\\hat\\tau$ = observed $-$ predicted\nloss: MSE vs. true $Y_{0t}(0)$", ORANGE_FILL)

arrow(15.3, 15.5, 18.7, 15.5)
arrow(15.3, 7, 18.7, 4.75)
arrow(34.3, 15.5, 38.2, 15.5)
arrow(51.8, 15.5, 55.7, 15.5)
arrow(71.8, 15.5, 75.7, 14)
arrow(71.8, 4.75, 75.7, 8)
ax.text(36.3, 16.6, "$h_k$", ha="center", color=INK2)
ax.text(53.7, 16.6, "$z_k$", ha="center", color=INK2)
import os
from config import FIGURES
os.makedirs(FIGURES, exist_ok=True)
fig.savefig(f"{FIGURES}/arch.pdf", bbox_inches="tight", pad_inches=0.02)
