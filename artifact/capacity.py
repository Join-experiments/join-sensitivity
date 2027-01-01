"""Check the finite-list results and reconstruct optimal plans that never edit T.
Python 3.11+, standard library. Run from any directory with assertions enabled.
"""

from pathlib import Path
from collections import Counter
from itertools import combinations, product
from fractions import Fraction as Q
import csv, json, argparse
from calibrate import grid, M

ROOT = Path(__file__).resolve().parent


def projections():
    inputs = (
        json.loads((ROOT / "orders.json").read_text())
        + json.loads((ROOT / "extra/scale10.json").read_text())["rows"]
    )
    records = {}
    for file in ["calibration.csv", "extra/scale10.csv"]:
        with (ROOT / file).open(newline="") as f:
            for r in csv.DictReader(f):
                if r["dataset"] in ["Orders", "TPC-H"]:
                    key = r["dataset"], r["variant"], r["setting"]
                    assert key not in records
                    records[key] = r
    assert len(inputs) == 8 and len(records) == 72
    for row in inputs:
        m, mrev = row["metrics"]
        for g in (m, mrev):
            assert g["total"] == row["count"] and g["X"] > 0 and g["W"] > 0
            assert g["nD"] >= g["maxS"] + 100 and g["nW"] >= g["maxR"] + 100
        for setting, qa, qb in grid():
            # Verify each monomial by comparing integers on one common denominator.
            h = (M - 1) // (M - qb)
            assert h == (M - 1) // (M - qa) and h <= 100
            rec = records[row["dataset"], row["variant"], setting]
            assert int(rec["count"]) == row["count"] and rec["exact"] == "True"
            assert (qa, qb, M) == tuple(int(rec[k]) for k in ("q_low_num", "q_high_num", "q_den"))
            v, d = int(rec["feasible_v"]), int(rec["feasible_k"])
            assert (v, d) == (int(rec["upper_v"]), int(rec["upper_k"]))
            candidates = []
            for s in range(h + 1):
                # F pivot, at an x attaining X, with s missing orders of weight W.
                if d == s and v == m["X"] + s * m["W"]:
                    candidates.append(("F", 0, s, 0))
                # R pivot. Extend a degree-A customer and a weight-W order.
                t = d - s
                if 0 <= t <= h and v == (m["A"] + s) * (m["W"] + t * m["D"]):
                    candidates.append(("R", s, 0, t))
            assert candidates
            # Recompute an upper bound for both orientations, all four pivots.
            # The inner pivot factors separate, hence a product of two maxima.
            for q in (qa, qb):
                p = [q**j * M ** (3 * h - j) for j in range(3 * h + 1)]
                for g in (m, mrev):
                    A, D, W, C, X = (g[k] for k in ("A", "D", "W", "C", "X"))
                    left = max((A + s) * p[s] for s in range(h + 1))
                    right = max(
                        (W + t * D + u) * p[t + u] for t, u in product(range(h + 1), repeat=2)
                    )
                    assert left * right <= v * p[d] * p[0]
                    assert all(
                        (X + l * max(D, W) + u * (C + l)) * p[l + u] <= v * p[d]
                        for l, u in product(range(h + 1), repeat=2)
                    )
            pivot, f, r, s = candidates[0]
            yield dict(
                dataset=row["dataset"],
                variant=row["variant"],
                setting=setting,
                h=h,
                pivot=pivot,
                add_F=f,
                add_R=r,
                add_S=s,
                add_T=0,
                value=v,
                cost=d,
                q_lo=qa,
                q_hi=qb,
                den=M,
            )


def amplified():
    # Exhaust the equality case on 3 x 3 graphs. Enumerate left clones and
    # supplier labels independently, without assuming full blocks are optimal.
    n = 0
    for r in [1, 2, 3]:
        for k in [1, 2, 3]:
            choices = list(combinations(range(3 * r), k * r))
            masks = {
                sum(1 << (3 * i + j) for i in {x // r for x in a} for j in {y // r for y in b})
                for a in choices
                for b in choices
            }
            orig = [
                sum(1 << (3 * i + j) for i in a for j in b)
                for a in combinations(range(3), k)
                for b in combinations(range(3), k)
            ]
            for G in range(512):
                assert any(G & m == m for m in masks) == any(G & m == m for m in orig)
                n += 1
    print("Cloned endpoint equivalences", n)


def empty():
    # For a last edit at R, only the list of T degrees and the chosen S
    # neighbors matter. Enumerate integer partitions for that component.
    # Additionally enumerate tiny labelled paths with every pivot below.
    def partitions(n, r):
        if not n:
            yield ()
        for j in range(1, min(n, r) + 1):
            for tail in partitions(n - j, j):
                yield (j,) + tail

    tests = 0
    for h, r in product(range(1, 10), range(1, 11)):
        for q in (Q(h, h + 1), Q(2 * h - 1, 2 * h + 1)):
            g = max(s * q**s for s in range(1, h + 1))
            alt = max(
                sum(p[:t]) * q ** (t + u)
                for t in range(1, h + 1)
                for u in range(1, h + 1)
                for p in partitions(u, r)
            )
            formula = max(j * q ** (j + (j + r - 1) // r) for j in range(1, h + 1))
            assert alt == formula and (alt == g * q) == (r >= h)
            tests += 1
    print("Empty-path partition checks", tests)
    for r in [1, 2, 3]:
        # A single x allows all constructive optima for the empty path.
        types = [
            list(product(range(3), [0])),
            list(product([0], range(3))),
            list(product(range(3), repeat=2)),
            list(product(range(3), range(r))),
        ]
        sets = [[p for j in range(1, 4) for p in combinations(t, j)] for t in types]
        for pivot in range(4):
            profile = Counter()
            for db in product(*(ls if i != pivot else [()] for i, ls in enumerate(sets))):
                f, R, S, T = db
                d = sum(map(len, db))
                if pivot == 0:
                    v = sum(y == yy and z == zz for x, y in R for yy, z in S for zz, b in T)
                elif pivot == 1:
                    v = len(f) * max(
                        Counter(y for y, z in S for zz, b in T if z == zz).values(), default=0
                    )
                elif pivot == 2:
                    v = len(f) * max(Counter(z for z, b in T).values())
                else:
                    v = len(f) * max(
                        Counter(z for x, y in R for yy, z in S if y == yy).values(), default=0
                    )
                profile[d] = max(profile[d], v)
            for q in (Q(1, 2), Q(2, 3), Q(3, 4), Q(5, 7)):
                value = max(v * q**d for d, v in profile.items())
                formula = max(i * q**i for i in range(1, 4)) * max(
                    j * q ** (j + (j + r - 1) // r) for j in range(1, 4)
                )
                assert value <= formula and (pivot != 1 or value == formula)
    print("Empty-path labelled comparisons", 3 * 4 * 4)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = list(projections())
    assert len(rows) == len({(r["dataset"], r["variant"], r["setting"]) for r in rows}) == 72
    print("Plans without T edits", len(rows), dict(Counter(r["pivot"] for r in rows)))
    print("Settings", dict(Counter((r["setting"], r["pivot"]) for r in rows)))
    if args.out:
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with (ROOT / "capacity.csv").open(newline="") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rows]
    amplified()
    empty()
