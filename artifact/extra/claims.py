"""Deterministic finite checks for the anchor proof, the cycle reduction and the screen.
Run with assertions enabled. These tests are not proofs for all queries.
"""

from pathlib import Path
from collections import Counter
from random import Random
from fractions import Fraction as F
from itertools import combinations, product
import json, sys, csv

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import mixed


def structure():
    stats = Counter()
    rng = Random(896354)
    for _ in range(20000):
        n = rng.randrange(3, 10)
        scopes = [
            set(rng.sample(range(n), rng.randrange(1, min(n, 5) + 1)))
            for j in range(rng.randrange(3, 9))
        ]
        if rng.randrange(2):
            scopes.append(set(rng.choice(scopes)))
        private = {i for i in range(len(scopes)) if rng.random() < 0.85}
        private.add(0)
        fresh = {v for v in range(n) if rng.randrange(2)}
        mixed.probe(scopes, private, fresh, stats)
        if len(set(map(frozenset, scopes))) < len(scopes):
            stats["repeated"] += 1
        if max(map(len, scopes)) >= 3:
            stats["high"] += 1
    print("20,000 extra labeled schemas", dict(stats))
    for data in [
        ("p", "xa", "yb", "xy", "xa", "yb"),
        ("pcd", "xac", "ybd", "xycd", "xacd", "ybcd"),
    ]:
        e = list(map(set, data))
        label, ob = mixed.classify(e, set(range(6)), set("".join(data)))
        assert label == "hard" and ob[:3] == (0, 1, 2)
        # Bound every possible direct-link rival with total edits at most K.
        k = 19
        h = 2 * k
        K = (len(data) - 1) * h
        N = 10 * (K + 2) ** 3
        q = F(2 * h - 1, 2 * h + 1)
        H = q**h * (h * N + k * k)
        rival = max(d * (d + 1) ** 2 * q**d for d in range(K + 1))
        assert rival < H - F(1, 5)
        print("Prior counterexample", data, "rival / target at most", float(rival / H))


def gap():
    branches = 0
    for m in range(4, 10):
        for k in range(1, 17):
            h = 2 * k
            K = (m - 1) * h
            N = 10 * (K + 2) ** 3
            q = F(2 * h - 1, 2 * h + 1)
            H = q**h * (h * N + k * k)
            assert (q.denominator - 1) // (q.denominator - q.numerator) == h
            for d in range(K + 1):
                bound = d * N + d * d // 4
                # Both endpoints, one endpoint and neither endpoint.
                assert d * (d + 1) ** 2 <= d * N
                assert all(a * (N + d - a) <= d * N for a in range(d + 1))
                assert all(
                    (d - c) * N + (d - c) ** 2 // 4 + c <= bound - int(c > 0) for c in range(d + 1)
                )
                no = q**d * (bound - int(d == h)) + F(1, 2000)
                assert no < H - F(1, 5) and no <= H * (1 - F(1, 10 * h * N))
                branches += 1
    print("Discounted no-instance margins", branches)
    # Exhaust the original-vertex choices for each graph on three labels per side.
    # Anchor contributions are counted symbolically. A missing link can be bought
    # at unit cost. This is an endpoint subproblem, not a full mixed-schema search.
    states = 0
    labels = range(3)
    subsets = [set(i for i in labels if mask >> i & 1) for mask in range(8)]
    for mask in range(512):
        edges = {(i, j) for i in labels for j in labels if mask >> (3 * i + j) & 1}
        grid = [
            (len(a), len(b), sum((i, j) in edges for i in a for j in b))
            for a, b in product(subsets, repeat=2)
        ]
        for k in (1, 2, 3):
            h = 2 * k
            K = 3 * h
            N = 10 * (K + 2) ** 3
            u, v = 2 * h - 1, 2 * h + 1
            weights = [u**i * v ** (16 - i) for i in range(17)]
            goal = (h * N + k * k) * weights[h]
            yes = any(a == b == k and z == k * k for a, b, z in grid)
            best = max(
                ((a + b) * N + z + c) * weights[a + b + c]
                for a, b, z in grid
                for c in range(a * b - z + 1)
            )
            assert (best >= goal) == yes
            states += 1
    print("All 3-by-3 endpoint and extra-link optimizations", states)


def dense():
    # Maximum double-cover edges on two independently chosen sides.
    tests = 0
    for n in range(2, 6):
        pairs = list(combinations(range(n), 2))
        for mask in range(1 << len(pairs)):
            edges = [p for i, p in enumerate(pairs) if mask >> i & 1]
            for k in range(2, n + 1):
                choices = list(map(set, combinations(range(n), k)))
                D = max(sum(i in a and j in a for i, j in edges) for a in choices)
                val = max(
                    sum(int(i in a and j in b) + int(j in a and i in b) for i, j in edges)
                    for a, b in product(choices, repeat=2)
                )
                assert 2 * D <= val <= 12 * D
                if len(edges) >= k // 2:
                    assert val + k <= 15 * D
                tests += 1
    print("Densest subgraph transfer inequalities", tests)


def screen():
    index = {
        (r["dataset"], r["variant"]): r["lower"][0]
        for f in ("orders", "public_profiles")
        for r in json.loads((root / (f + ".json")).read_text())
    }
    tally = Counter()
    with (root / "calibration.csv").open() as f:
        for r in csv.DictReader(f):
            label = r["dataset"], r["variant"]
            L = index[label]
            bounds = []
            for col in ("q_low_num", "q_high_num"):
                q = F(int(r[col]), int(r["q_den"]))
                h = (q.denominator - 1) // (q.denominator - q.numerator)
                bounds.append((h * q**h) ** 3 >= L)
            assert bounds[0] == bounds[1]
            flag = bounds[0]
            win = r["gain_125"] == "True"
            tally["all"] += 1
            tally["tie"] += r["equal"] == "True"
            tally["flag"] += flag
            tally["flag public"] += flag and label[0] not in ("Orders", "TPC-H")
            tally["win"] += win
            tally["flag win"] += flag and win
            tally["laplace win"] += win and r["setting"].startswith("laplace")
    print("Post hoc diagnostic", dict(tally))
    assert list(tally.values()) == [162, 76, 46, 16, 57, 46, 23]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    structure()
    gap()
    dense()
    screen()
