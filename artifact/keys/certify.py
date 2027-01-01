"""Verify key-aware bounds from regenerated summaries with integer arithmetic.
Run with Python 3.11 or later, assertions enabled. No third-party packages.
"""

import argparse
import csv
import json
from fractions import Fraction as F
from pathlib import Path


def log_bounds(z):
    # log(z) = 2 atanh((z-1)/(z+1)), 1 <= z <= 2.
    t = F(z - 1, z + 1)
    assert 0 <= t <= F(1, 3)
    lo = 2 * sum(t**i / i for i in range(1, 57, 2))
    return lo, lo + 2 * t**57 / (57 * (1 - t * t))


def beta_range(delta_exponent):
    n = 2 * 10**delta_exponent
    k = n.bit_length() - 1
    limits = [k * a + b for a, b in zip(log_bounds(F(2)), log_bounds(F(n, 2**k)))]
    return tuple(F(2, 5) / x for x in reversed(limits))


DEN = 10**20


def discounts():
    def exp_minus(b, k):
        assert 0 < b < 1
        v = F(1)
        for i in range(k, 0, -1):
            v = 1 - b * v / i
        return v

    grid = [(f"beta{n / 100:.2f}", (F(n, 100), F(n, 100))) for n in [1, 2, 4, 8, 16, 32, 64]]
    grid.extend((f"laplace1e-{i}", beta_range(i)) for i in [7, 9])
    for name, (a, b) in grid:
        # The alternating series brackets exp(-beta). Round outward.
        low = int(exp_minus(b, 25) * DEN)
        high = -((-exp_minus(a, 24) * DEN) // 1)
        assert 0 < low <= high < DEN and high - low <= 4
        yield name, low, high


def best(pairs, qlo, qhi):
    # pairs = [(undiscounted count, cost, first budget, second budget), ...]
    # Maximizers at both endpoints maximize throughout, by pairwise monotonicity.
    deg = max(p[1] for p in pairs)
    w = [[q**i * DEN ** (deg - i) for i in range(deg + 1)] for q in (qlo, qhi)]
    winner = max(pairs, key=lambda p: p[0] * w[0][p[1]])
    assert all(v * w[1][k] <= winner[0] * w[1][winner[1]] for v, k, _, _ in pairs)
    return winner


def assess(m, name, qlo, qhi):
    assert all(m[k] for k in ["unique_customer", "unique_order", "covered"])
    X, W, C, D, E = (m[k] for k in ["X", "W", "C", "D", "E"])
    assert X >= max(E, D, 1) and C >= 1 and W >= D
    h = (DEN - 1) // (DEN - qhi)
    assert h <= m["available"]
    up = best(
        [(X + l * W + u * (C + l), l + u, l, u) for l in range(h + 1) for u in range(h + 1)],
        qlo,
        qhi,
    )
    lo = best([(X + l * W, l, l, 0) for l in range(h + 1)], qlo, qhi)
    for q in [qlo, qhi]:
        assert lo[0] * F(q, DEN) ** lo[1] <= up[0] * F(q, DEN) ** up[1]
    exact = lo[:2] == up[:2]

    # For a Laplace release, calculate the expected absolute error using
    # sensitivity itself. Upper endpoints here are mathematical bounds only.
    def dec(v, ceil):
        scale = 10**10
        i = -((-v * scale) // 1) if ceil else (v * scale) // 1
        return f"{i // scale}.{i % scale:010d}"

    low = lo[0] * F(qlo, DEN) ** lo[1]
    high = up[0] * F(qhi, DEN) ** up[1]
    factor = F(250, m["count"]) if name.startswith("laplace") else None
    return dict(
        workload=m["dataset"],
        scale=m["variant"],
        count=m["count"],
        setting=name,
        q_lo_numerator=qlo,
        q_hi_numerator=qhi,
        q_denominator=DEN,
        h=h,
        feasible_v=lo[0],
        feasible_k=lo[1],
        upper_v=up[0],
        upper_k=up[1],
        upper_l=up[2],
        upper_u=up[3],
        certified=exact,
        sensitivity_low=dec(low, False),
        sensitivity_high=dec(high, True),
        laplace_error_pct_low=dec(factor * low, False) if factor else "",
        laplace_error_pct_high=dec(factor * high, True) if factor else "",
    )


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path(__file__).with_name("metrics.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.metrics.read_text(encoding="utf8"))
    rows = [assess(m, *spec) for m in data for spec in discounts()]
    assert len(rows) == len({(r["workload"], r["scale"], r["setting"]) for r in rows}) == 54
    successes = sum(r["certified"] for r in rows)
    print("Exact certificates", successes, "of", len(rows))
    for r in rows:
        if r["setting"] == "laplace1e-7":
            assert r["certified"]
            print(
                r["workload"],
                r["scale"],
                r["feasible_v"],
                r["feasible_k"],
                r["sensitivity_low"],
                r["laplace_error_pct_low"],
                r["laplace_error_pct_high"],
            )
    if args.out:
        with args.out.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with Path(__file__).with_name("certificates.csv").open(encoding="utf8", newline="") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rows]
        print("Full CSV verified")


if __name__ == "__main__":
    main()
