# Drawing of Fig. 2: the Landau levels of the A transition at K and K' in a field.
# A schematic in inches on one canvas, not computed from the model.
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Polygon, FancyArrowPatch
from paperstyle import COL, color

INK, GREY = "#1A1A1A", "#8C8C8C"
LEVEL, BAND, THIN = 0.9, 0.8, 0.5  # line widths in pt
VX = r"$v^{\!x}$"


def line(ax, x0, x1, y0, y1=None, c=INK, lw=LEVEL, ls="-", z=6):
    ax.plot([x0, x1], [y0, y0 if y1 is None else y1], color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", dash_capstyle="butt")


def varrow(ax, x, y0, y1, c=INK, lw=0.6, hl=0.05, hw=0.034):
    # vertical arrow from y0 to y1, tip on the edge of the level line
    s = np.sign(y1 - y0)
    y1 = y1 - s * LEVEL / 2 / 72
    ax.plot([x, x], [y0, y1 - s * hl * 0.7], color=c, lw=lw, zorder=5, solid_capstyle="butt")
    ax.add_patch(Polygon([(x, y1), (x - hw / 2, y1 - s * hl), (x, y1 - s * hl * 0.78), (x + hw / 2, y1 - s * hl)], closed=True, fc=c, ec="none", zorder=5))


def brace(ax, x, y0, y1, w, lw=0.6):
    # curly brace from y0 to y1 with its tip at x + w
    m, h = (y0 + y1) / 2, w / 2
    r = min(abs(w) * 0.9, (y1 - y0) / 4)
    v = [(x, y0), (x + h, y0), (x + h, y0 + r), (x + h, m - r), (x + h, m), (x + w, m), (x + h, m), (x + h, m + r), (x + h, y1 - r), (x + h, y1), (x, y1)]
    k = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3]
    ax.add_patch(PathPatch(Path(v, k), fc="none", ec=INK, lw=lw, capstyle="round", joinstyle="round", zorder=4))


def text(ax, x, y, s, ha="center", va="center", c=INK, fs=8):
    ax.text(x, y, s, ha=ha, va=va, color=c, fontsize=fs, zorder=8)


def valley(ax, x, y, name, up):
    # valley name with a small spin arrow
    w = 0.055 if up else 0.075
    text(ax, x - w, y - 0.035, rf"${name}$", va="baseline", fs=9)
    a, b = (y - 0.055, y + 0.055) if up else (y + 0.055, y - 0.055)
    varrow(ax, x + w + 0.02, a, b, lw=0.6, hl=0.045, hw=0.036)


def link(ax, x0, y0, x1, y1, bulge):
    # curved double arrow between the ends of two levels
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={bulge}", arrowstyle="<|-|>,head_length=1.5,head_width=0.75",
                                 color=INK, lw=0.6, shrinkA=0.5, shrinkB=0.5, zorder=7, mutation_scale=1))


def sheets_sketch():
    H = 2.36
    fig = plt.figure(figsize=(COL, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, COL)
    ax.set_ylim(0, H)
    ax.axis("off")
    xK, half, depth = 1.02, 0.43, 0.70
    we, wh, d, N = 0.176, 0.150, 0.130, 4
    Ec, Ev = 1.455, 0.825
    EF = 0.5 * (Ec + Ev)
    wall = lambda y: half * np.sqrt(y / depth)
    for sgn, dv, name in ((1, d, "K"), (-1, -d, "K'")):
        x0 = xK if sgn > 0 else COL - xK
        for e, s, w, lab in ((Ec, 1, we, r"$\Pi_c$"), (Ev + dv, -1, wh, r"$\Pi_v$")):
            # band and its first N Landau levels
            u = np.linspace(-1, 1, 200) * wall((N - .5) * w + 0.06)
            ax.plot(x0 + u, e + s * depth * (u / half) ** 2, color=GREY, lw=BAND, zorder=2, solid_capstyle="butt")
            Y = [e + s * (n + .5) * w for n in range(N)]
            for n in range(N):
                line(ax, x0 - wall((n + .5) * w), x0 + wall((n + .5) * w), Y[n])
            # v^x arrow and brace on the outer side
            out = -sgn
            x1, x2 = x0 + out * (wall(1.5 * w) + 0.015), x0 + out * (wall(2.5 * w) + 0.015)
            link(ax, x1, Y[1], x2, Y[2], 0.75 * out * s)
            text(ax, x2 + out * 0.165, 0.5 * (Y[1] + Y[2]), VX, fs=8)
            y0, y1 = sorted((Y[0], Y[-1]))
            brace(ax, x0 + out * (wall((N - .5) * we) + 0.22), y0, y1, out * 0.08)
            text(ax, x0 + out * (wall((N - .5) * we) + 0.325), (y0 + y1) / 2, lab, ha="right" if out < 0 else "left", fs=8.5)
        # A transition
        varrow(ax, x0, Ev + dv - .5 * wh, Ec + .5 * we, c=color["MoS2"], lw=1.0, hl=0.075, hw=0.052)
        text(ax, x0 - sgn * 0.06, EF + 0.075, rf"$E_A({name})$", ha="right" if sgn > 0 else "left", va="baseline", c=color["MoS2"])
        valley(ax, x0, H - 0.11, name, sgn > 0)
    # zero-field band edges and the Fermi level
    for e in (Ec, Ev):
        for a, b in ((xK - 0.28, COL / 2 - 0.175), (COL / 2 + 0.175, COL - xK + 0.28)):
            line(ax, a, b, e, c=GREY, lw=THIN, ls=(0, (3, 2)), z=1)
        text(ax, COL / 2, e, r"$B=0$", c="#6E6E6E", fs=8)
    line(ax, 0.10, COL - 0.10, EF, lw=THIN, ls=(0, (6, 2, 1, 2)), z=1)
    text(ax, COL / 2, EF + 0.055, r"$E_F$", va="baseline")
    return fig
