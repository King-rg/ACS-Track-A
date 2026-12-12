"""Shared visual conventions for the A2 learning-goal figures."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from analysis import select


INK = "#172f43"
MUTED = "#495f6b"
RULE = "#ced9dc"
PAPER = "#ffffff"
KERNEL = {"dense": "#235a91", "csr": "#087a6d"}
PATTERN = {"random": "#704b99", "band": "#b7541c"}
DISPLAY = {"dense": "Dense", "csr": "CSR", "random": "Random", "band": "Banded"}
SWEEPS = {"random": "density", "band": "banded_density"}


def text(fig, x, top, message, size=12, color=INK, weight="normal", **kw):
    W, H = fig.get_size_inches()
    return fig.text(x / W, 1 - top / H, message, fontsize=size, va="top",
                    color=color, fontweight=weight, **kw)


def rule(fig, top):
    W, H = fig.get_size_inches()
    fig.add_artist(Line2D([.48/W, (W-.43)/W], [1-top/H]*2,
                          transform=fig.transFigure, color=RULE, lw=1))


def goal(fig, x, top, number, title):
    text(fig, x, top+.025, f"GOAL {number}", 11, "#067266", "bold")
    text(fig, x+.95, top-.03, title, 18, INK, "bold")


def axes(fig, x, top, width, height, xlabel="", ylabel=""):
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x/W, 1-(top+height)/H, width/W, height/H])
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color=RULE, linewidth=.7, alpha=.8)
    ax.set_axisbelow(True)
    return ax


def line(ax, rows, x, y, color, label, *, dashed=False, band=True, xscale=1):
    rows = sorted(rows, key=lambda v: v[x])
    xs = [v[x]*xscale for v in rows]
    ax.plot(xs, [v[y] for v in rows], color=color, label=label,
            ls="--" if dashed else "-", lw=1.8, marker="s" if dashed else "o", ms=2.1 if len(rows)>30 else 3.8)
    if band:
        ax.fill_between(xs, [v[y+"_q25"] for v in rows], [v[y+"_q75"] for v in rows],
                        facecolor=color, alpha=.12, linewidth=0)


def key(ax, **kwargs):
    kwargs.setdefault("fontsize",9.5)
    ax.legend(frameon=False, handlelength=2, columnspacing=1.1, **kwargs)


def human_ticks(ax, axis, ticks):
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_ticks(ticks)
    target.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    target.set_minor_formatter(plt.NullFormatter())


def sweep_rows(data, pattern, fmt="csr"):
    return select(data, study=SWEEPS[pattern], format=fmt)


def first_loss(rows, metric, wins):
    rows = sorted(rows, key=lambda row: row["density"])
    for lower, upper in zip(rows, rows[1:]):
        if wins(lower[metric]) and not wins(upper[metric]):
            return f"{100*lower['density']:g}–{100*upper['density']:g}%"
    return "no observed crossing"
