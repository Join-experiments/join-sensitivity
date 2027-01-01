"""Exact interval tests for exp(-beta). Standard library, no raw inputs needed."""

from fractions import Fraction as F
from functools import lru_cache
import argparse, csv, json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
M = 10**18
EPS = F(4, 5)


def log_interval(n):
    # ln n = j ln 2 + ln(n / 2**j). Geometric bound on positive tail.
    def small(x):
        z = (x - 1) / (x + 1)
        assert F(0) <= z <= F(1, 3)
        a = 2 * sum(z**i / i for i in range(1, 48, 2))
        return a, a + 2 * z**49 / (49 * (1 - z * z))

    j = n.bit_length() - 1
    return tuple(j * a + b for a, b in zip(small(F(2)), small(F(n, 2**j))))


def expneg(x, k):
    assert 0 <= x <= 1
    term = total = F(1)
    for i in range(1, k + 1):
        term *= -x / i
        total += term
    return total


def discount(a, b):
    # (-x)^i/i! decreases in magnitude. Odd/even partial sums bracket exp(-x).
    l = F(int(M * a), M)
    u = F(-((-M * b) // 1), M)
    low = int(M * expneg(u, 21))
    high = -((-M * expneg(l, 20)) // 1)
    assert 0 < low <= high < M and high - low <= 5
    return low, high


def grid():
    for c in (1, 2, 4, 8, 16, 32, 64):
        beta = F(c, 100)
        yield f"beta{float(beta):.2f}", *discount(beta, beta)
    for exp in (7, 9):
        l, u = log_interval(2 * 10**exp)
        yield f"laplace1e-{exp}", *discount(EPS / (2 * u), EPS / (2 * l))


@lru_cache(None)
def factors(q, d):
    return [q**k * M ** (d - k) for k in range(d + 1)]


def optimum(values, l, u):
    # If one monomial wins at both endpoints it wins throughout the interval.
    d = len(values) - 1
    a, b = factors(l, d), factors(u, d)
    k = max(range(d + 1), key=lambda j: values[j] * a[j])
    assert values[k] * b[k] == max(v * w for v, w in zip(values, b))
    return values[k], k


def score(pair, q):
    v, k = pair
    return v * F(q, M) ** k


def evaluate(p, name, l, u):
    cap = p["cap"]
    assert u * (cap + 1) <= cap * M
    assert all(len(p[a]) == 3 * cap + 1 for a in ("lower", "upper", "residual"))
    lo, hi, rs = [optimum(p[a], l, u) for a in ("lower", "upper", "residual")]
    # Exact closure uses identical count AND exponent, not rounded values.
    assert all(score(lo, t) <= min(score(hi, t), score(rs, t)) for t in (l, u))
    exact = lo == hi or lo == rs
    low = score(lo, l)
    high = min(score(hi, u), score(rs, u))
    bl, bu = score(rs, l), score(rs, u)
    unit = 2 / (EPS * p["count"]) if "laplace" in name else None

    def dec(x, upper=False):
        # Outward rounding on a fixed decimal grid. No binary float intermediate.
        scale = 10**16
        value = -((-x * scale) // 1) if upper else (x * scale) // 1
        assert F(value, scale) >= x if upper else F(value, scale) <= x
        a, b = divmod(value, scale)
        return f"{a}.{b:016d}"

    return dict(
        dataset=p["dataset"],
        variant=p["variant"],
        setting=name,
        count=p["count"],
        q_low_num=l,
        q_high_num=u,
        q_den=M,
        exact=exact,
        equal=lo == rs,
        feasible_v=lo[0],
        feasible_k=lo[1],
        upper_v=hi[0],
        upper_k=hi[1],
        B_v=rs[0],
        B_k=rs[1],
        S_low=dec(low),
        S_high=dec(high, True),
        B_low=dec(bl),
        B_high=dec(bu, True),
        ratio_min=dec(max(F(1), bl / high)),
        ratio_max=dec(bu / low, True),
        gain_125=4 * bl >= 5 * high,
        S_below_1pct_B_above=100 * unit * high < 1 < 100 * unit * bl if unit else "",
        S_MAE_pct_low=dec(100 * unit * low) if unit else "",
        S_MAE_pct_high=dec(100 * unit * high, True) if unit else "",
        B_MAE_pct=dec(100 * unit * bu, True) if unit else "",
    )


def rows(folder):
    allrows = []
    for f, n in [("public_profiles", 12), ("orders", 6)]:
        inputs = json.loads((folder / (f + ".json")).read_text(encoding="utf8"))
        assert len(inputs) == n
        for p in inputs:
            for spec in grid():
                allrows.append(evaluate(p, *spec))
    assert len(set((r["dataset"], r["variant"], r["setting"]) for r in allrows)) == 162
    return allrows


def save(records, path):
    with path.open("w", newline="", encoding="utf8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default=ROOT, type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rr = rows(args.profiles)
    if args.out:
        save(rr, args.out)
    else:
        with (ROOT / "calibration.csv").open(encoding="utf8") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rr]
    for name, *_ in grid():
        for label in ("public", "TPC-H", "Orders"):
            sub = [
                r
                for r in rr
                if r["setting"] == name
                and (r["dataset"] if r["dataset"] in ("TPC-H", "Orders") else "public") == label
            ]
            print(
                name,
                label,
                "certified",
                sum(r["exact"] for r in sub),
                "equal",
                sum(r["equal"] for r in sub),
                "gain>=1.25",
                sum(r["gain_125"] for r in sub),
                "median ratio at least",
                round(median(float(r["ratio_min"]) for r in sub), 5),
            )
