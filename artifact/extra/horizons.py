"""Rebuild the horizon breakdown in the paper from the archived calibration.
Run with no options for exact checks, or pass --draw to build horizons.pdf.
"""

import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

base = Path(__file__).resolve().parents[1]


def summarize():
    with (base / "calibration.csv").open(encoding="utf-8", newline="") as inp:
        cases = list(csv.DictReader(inp))
    by_setting = defaultdict(Counter)
    groups = defaultdict(Counter)
    work = defaultdict(set)
    for row in cases:
        setting = row["setting"]
        tag = (row["dataset"], row["variant"])
        assert tag not in work[setting]
        work[setting].add(tag)
        v, k, w, j = (int(row[t]) for t in ("feasible_v", "feasible_k", "B_v", "B_k"))
        assert (v, k) == (int(row["upper_v"]), int(row["upper_k"]))
        assert row["exact"] == "True" and v > 0
        outcomes = set()
        for col in ["q_low_num", "q_high_num"]:
            q = F(int(row[col]), int(row["q_den"]))
            h = (q.denominator - 1) // (q.denominator - q.numerator)
            # The quotient is monotone between the two endpoints.
            ratio = F(w, v) * q ** (j - k)
            assert ratio >= 1
            outcomes.add((h, 0 if ratio == 1 else 2 if 4 * ratio >= 5 else 1))
        assert len(outcomes) == 1
        h, r = outcomes.pop()
        assert (r == 0) == (row["equal"] == "True")
        assert (r == 2) == (row["gain_125"] == "True")
        by_setting[h, setting][r] += 1
        groups["All"][r] += 1
        groups["h<=13" if h <= 13 else "h>=25"][r] += 1
        groups["Orders" if tag[0] in ("Orders", "TPC-H") else "Public"][r] += 1
        if setting.startswith("laplace"):
            groups["Laplace"][r] += 1
    assert len(cases) == 162 and len(work) == len(by_setting) == 9
    assert all(s == work["beta0.01"] and len(s) == 18 for s in work.values())

    def counts(c):
        return tuple(c[k] for k in range(3))

    rows = [(h, s, counts(c)) for (h, s), c in sorted(by_setting.items())]
    assert [h for h, s, n in rows] == [2, 3, 6, 13, 25, 42, 50, 54, 100]
    assert counts(groups["h<=13"]) == (67, 5, 0)
    assert counts(groups["h>=25"]) == (9, 24, 57)
    assert counts(groups["All"]) == (76, 29, 57)
    assert groups["Laplace"][2] == 23
    print("h / setting / tie, positive below 20%, at least 20%")
    for h, s, n in rows:
        print(h, s, *n)
    for group, c in groups.items():
        print(group, *counts(c))
    return rows


def draw(rows):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    mpl.rcParams.update(
        {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
    )
    ink = "#132d42"
    colors = ["#dce5ed", "#eda553", "#006964"]
    fig = plt.figure(figsize=(3.32, 2.02))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 332), ylim=(0, 202))
    ax.axis("off")

    def tag(x, y, s, align="left", color=ink, size=7.6, bold=False):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=align,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
        )

    for x, t, c in zip([1, 79, 216], ["No gain", "Gain below 20%", "Gain ≥ 20%"], colors):
        ax.add_patch(Rectangle((x, 187), 10, 10, fc=c))
        tag(x + 15, 192, t, bold=True, size=7.3)
    tag(4, 170, "Setting", bold=True)
    tag(80, 170, "$h$", align="right", bold=True)
    tag(210, 170, "Workloads per setting", align="center", bold=True)
    ax.plot([0, 332], [161, 161], color="#9caebc", lw=0.55)
    for i, (h, s, counts) in enumerate(rows):
        y = 150 - i * 17.5
        label = (
            (r"$\beta=" + s[4:] + "$")
            if s.startswith("beta")
            else (r"$\delta=10^{-" + s[-1] + "}$")
        )
        tag(4, y, label, size=7.7)
        tag(80, y, str(h), align="right", size=7.8)
        x = 92
        for j, n in enumerate(counts):
            if n == 0:
                continue
            width = n * 13.25
            ax.add_patch(Rectangle((x, y - 7), width, 14, fc=colors[j], ec="white", lw=0.5))
            tag(x + width / 2, y, str(n), "center", "white" if j == 2 else ink, 7.25, True)
            x += width
    fig.savefig(base.parent / "horizons.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draw", action="store_true")
    args = ap.parse_args()
    rows = summarize()
    if args.draw:
        draw(rows)
