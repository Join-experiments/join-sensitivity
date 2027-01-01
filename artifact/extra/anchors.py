"""Produce the labeled bipartite block diagram in the proof."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
f = plt.figure(figsize=(3.29, 1.46))
ax = f.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 3.29)
ax.set_ylim(0, 1.46)
ax.axis("off")
ink = "#132d42"
green = "#006b68"
for i, (name, color) in enumerate([("Anchors", ink), ("Vertices", ink)]):
    ax.text(
        1.39 + 1.23 * i,
        1.305,
        name,
        fontsize=8.1,
        ha="center",
        va="center",
        fontweight="bold",
        color=color,
    )
    ax.text(
        0.69,
        0.89 - 0.546 * i,
        name,
        fontsize=8.1,
        ha="right",
        va="center",
        fontweight="bold",
        color=color,
    )
for i, j, s, sub, c, fc in [
    (0, 0, "No edges", "0 pairs", ink, "#e9eef3"),
    (1, 0, "Complete", "N per vertex", green, "#dcf2ee"),
    (0, 1, "Complete", "N per vertex", green, "#dcf2ee"),
    (1, 1, "Input graph", "Biclique bonus", "#934209", "#ffeed9"),
]:
    x, y = 0.79 + 1.23 * i, 0.63 - 0.546 * j
    ax.add_patch(Rectangle((x, y), 1.20, 0.514, facecolor=fc, edgecolor="none"))
    ax.text(
        x + 0.6, y + 0.327, s, fontsize=8.05, va="center", ha="center", color=c, fontweight="bold"
    )
    ax.text(x + 0.6, y + 0.145, sub, fontsize=7.15, va="center", ha="center", color=c)
f.savefig(Path(__file__).resolve().parents[2] / "anchors.pdf", metadata={"CreationDate": None})
