"""Figure style of the paper, for the notebooks.

Computer Modern like the text, 8 pt labels and 7 pt ticks at the printed size, ticks inside on all four sides,
a 0.6 pt box, panel letters at the top left above the axes, frameless legends. Widths: 3.4 in (one column)
and 7.0 in (full page).

    import paperstyle as ps
    fig, ax = plt.subplots(figsize=(ps.COL, 2.4))
    ax.plot(x, y, color=ps.color["MoS2"])
    ps.letter(ax, "(a)")
    ps.save(fig, "name")          # ../figures/name.pdf and name.png
"""
import logging
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb

logging.getLogger("fontTools").setLevel(logging.ERROR)    # quiet font-embedding warnings when saving PDFs

COL, PAGE = 3.4, 7.0                  # figure widths (inches)
MAIN, SECOND, GUIDE = 1.1, 0.9, 0.6   # line widths: main curves, second curves, guide lines

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.6,
    "axes.linewidth": 0.6, "lines.linewidth": MAIN, "lines.solid_capstyle": "round",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "axes.labelpad": 2.5, "savefig.dpi": 300, "pdf.fonttype": 42,
    "figure.dpi": 150})

# one color per material, the same in every figure; `cycle` is the same four colors for anything else
color = {"MoS2": "#0072B2", "MoSe2": "#D55E00", "WS2": "#009E73", "WSe2": "#CC79A7"}
names = {"MoS2": r"$\mathrm{MoS_2}$", "MoSe2": r"$\mathrm{MoSe_2}$", "WS2": r"$\mathrm{WS_2}$", "WSe2": r"$\mathrm{WSe_2}$"}
cycle = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
INK, GREY, LIGHT = "#222222", "#8A8A8A", "#D9D9D9"
unit = r"$\chi$ ($10^{-4}\,\mathrm{A\,m\,V^{-2}\,s^{-1}\,T^{-1}}$)"  # TMD injection coefficient over B


def letter(ax, s, dx=0.0, dy=1.035, **kw):
    # panel letter at the top left, just above the axes
    ax.text(dx, dy, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, **kw)


def shade(c, f):
    # mix color c with white, f = 0 (none) to 1 (white)
    return tuple(x + f * (1 - x) for x in to_rgb(c))


def arrow(ax, p, q, color=INK, lw=0.8):
    # straight arrow from point p to point q
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.11", color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=6)


def save(fig, name, folder="../figures"):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(f"{folder}/{name}.pdf")
    fig.savefig(f"{folder}/{name}.png", dpi=300)
