"""Recompute Table 3 medians and paired costs from the 12 main public workloads."""

from collections import defaultdict
from pathlib import Path
from statistics import median
from fractions import Fraction as Q
import json, csv

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable assertions")
with (root / "calibration.csv").open(newline="") as f:
    panel = {
        (r["dataset"], r["variant"])
        for r in csv.DictReader(f)
        if r["dataset"] not in ("Orders", "TPC-H")
    }
assert len(panel) == 12
rows = defaultdict(dict)
for r in json.loads((root / "extra/pathbench.json").read_text()):
    key = r["name"], r["variant"]
    if key not in panel:
        continue
    assert r["method"] not in rows[key] and len(r["samples_ns"]) == 3
    rows[key][r["method"]] = r
assert set(rows) == panel
for x in rows.values():
    l, u, b = x["bracket"]["value"]
    assert l == u and b == x["residual"]["value"]


def ms(x, m):
    return median(x[m]["samples_ns"]) / 1e6


for m in ("elastic", "est", "residual", "bracket"):
    ratio = [
        Q(x[m]["value"], x["bracket"]["value"][0]) if m != "bracket" else Q(1)
        for x in rows.values()
    ]
    print(
        m,
        "median bound/exact %.2f, time %.1f ms, peak %.1f MiB"
        % (
            float(median(ratio)),
            median(ms(x, m) for x in rows.values()),
            median(x[m]["peak_wset"] / 2**20 for x in rows.values()),
        ),
    )
for variant in ("all", "copies", "split"):
    sub = [x for (_, v), x in rows.items() if variant == "all" or variant == v]
    cost = [ms(x, "bracket") / ms(x, "residual") for x in sub]
    gain = [1 - Q(x["bracket"]["value"][0], x["residual"]["value"]) for x in sub]
    assert min(cost) > 1
    print(
        variant,
        "n",
        len(sub),
        "median paired cost %.3f, median gain %.3f%%, at least 20%%"
        % (median(cost), 100 * float(median(gain))),
        sum(g >= Q(1, 5) for g in gain),
    )
