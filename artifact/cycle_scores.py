"""Closure, residual, and exact triangle optimizers. Exact integer comparisons.
Inputs are materialized marginal statistics from cycle_counts.py. All tables nonempty.
"""

import argparse, csv, json, math, random
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from functools import lru_cache
import numpy as np

ROOT = Path(__file__).parent
GRID = (10, 40, 80, 320)


@lru_cache(None)
def weights(n):
    h = n - 1
    return [(n - 1) ** j * n ** (3 * h - j) for j in range(3 * h + 1)]


def pareto(coeff):
    # The square's mixed coefficients are symmetric. Sort linear coefficients.
    if len(coeff[0]) == 1:
        return [(max(x[0] for x in coeff),)]
    rows = set((H, *sorted((a, b, 1), reverse=True)) for H, a, b in coeff)
    return [
        r
        for r in sorted(rows, reverse=True)
        if not any(t != r and all(y >= x for y, x in zip(t, r)) for t in rows)
    ]


def tri_exact(pairs, n):
    h = n - 1
    w = weights(n)
    # First j with i+gap+j >= q^2/(1-q^2). At an exact tie keep the shorter plan.
    r = ((n - 1) ** 2 + 2 * n - 2) // (2 * n - 1)
    ans = 0
    for i, d in pairs:
        gap = d - 2 * i
        k = max(0, min(h - i, gap))
        ans = max(ans, (i + k) * w[k])
        # Beyond saturation, each further common value costs two edits.
        # gap > h cannot improve the preceding affine maximum.
        if gap <= h:
            j = max(0, r - i - gap)
            ans = max(ans, (i + gap + j) * w[gap + 2 * j])
    return ans


def closure(rows, n):
    w = weights(n)
    h = n - 1
    if len(rows[0]) == 1:
        H = rows[0][0]
        k = max(0, h - H)
        return (H + k) * w[k]
    best = 0
    for H, a, b, c in rows:
        best = max(best, H * w[0])
        if a * h <= H and h * h <= H:
            continue
        # Three lists of marginal gains a-i, b-j, c-k. Pick their largest remaining item.
        x = y = z = 0
        v = H
        for k in range(3 * h):
            u = a - x if x < h else -n
            t = b - y if y < h else -n
            r = c - z if z < h else -n
            if u >= t and u >= r:
                x += 1
                v += k + u
            elif t >= r:
                y += 1
                v += k + t
            else:
                z += 1
                v += k + r
            p = v * w[k + 1]
            if p > best:
                best = p
    return best


def triangle_residual(H, n):
    w = weights(n)
    h = n - 1
    if h * h <= H:
        return H * w[0]
    # For a fixed sum, the product peaks at balanced budgets.
    return max((H + k + (k // 2) * ((k + 1) // 2)) * w[k] for k in range(2 * h + 1))


def scalar(rows, n):
    w = weights(n)
    h = n - 1
    if len(rows[0]) == 1:
        return triangle_residual(rows[0][0], n)
    best = 0
    for H, a, b, c in rows:
        best = max(best, H * w[0])
        if a * h <= H and h**3 <= H:
            continue
        for i in range(h + 1):
            for j in range(i + 1):
                v = H + a * i + b * j + i * j
                slope = c + i + j + i * j
                k = min(j, max(0, h - v // slope)) if slope else 0
                val = (v + slope * k) * w[i + j + k]
                if val > best:
                    best = val
    return best


@lru_cache(None)
def sorted_indices(n):
    return np.tril_indices(n)


def vector(rows, n):
    w = weights(n)
    h = n - 1
    if len(rows[0]) == 1:
        return triangle_residual(rows[0][0], n)
    best = 0
    for H, a, b, c in rows:
        best = max(best, H * w[0])
        if a * h <= H and h**3 <= H:
            continue
        assert H + 3 * a * h + 3 * h * h + h**3 < 2**62
        i, j = sorted_indices(n)
        v = H + a * i + b * j + i * j
        slope = c + i + j + i * j
        k = np.where(slope > 0, np.minimum(j, np.maximum(0, h - v // np.maximum(1, slope))), 0)
        gains = np.zeros(3 * h + 1, dtype=np.int64)
        np.maximum.at(gains, i + j + k, v + slope * k)
        best = max(best, max(v * w[l] for l, v in enumerate(gains.tolist())))
    return best


def quadratic(n, A, B, C, lo, hi, offset):
    """Maximize q^(2j+offset) (A j^2+B j+C) on one interval.
    Difference sign from j to j+1 is the sign of -a j^2+b j+c.
    """
    if lo > hi:
        return 0
    w = weights(n)

    def score(j):
        return ((A * j + B) * j + C) * w[2 * j + offset]

    if lo == hi:
        return score(lo)
    a = (2 * n - 1) * A
    b = 2 * (n - 1) ** 2 * A - (2 * n - 1) * B
    c = (n - 1) ** 2 * (A + B) - (2 * n - 1) * C
    disc = b * b + 4 * a * c
    if disc < 0:
        return score(lo)
    end = (b + math.isqrt(disc)) // (2 * a) + 1
    return max(score(lo), score(hi), score(max(lo, min(hi, end))))


def analytic(rows, n):
    """Additional baseline. Linear search for the square and constant candidates for a triangle."""
    h = n - 1
    w = weights(n)
    if len(rows[0]) == 1:
        H = rows[0][0]
        if H >= h * h:
            return w[0] * H
        return max(quadratic(n, 1, 2, H, 0, h, 0), quadratic(n, 1, 3, H + 1, 0, h - 1, 1))
    best = 0
    for H, a, b, c in rows:
        best = max(best, H * w[0])
        if a * h <= H and h**3 <= H:
            continue
        for i in range(h + 1):
            # Remaining choices j,k satisfy 0<=k<=j<=i.
            v = H + a * i
            d = i + 1
            e = b + i
            f = c + i
            # The boundaries k=0 and j=i are affine in the other coordinate.
            j = max(0, min(i, h - v // e)) if e else 0
            best = max(best, (v + e * j) * w[i + j])
            base = v + e * i
            slope = f + d * i
            k = max(0, min(i, h - base // slope)) if slope else 0
            best = max(best, (base + k * slope) * w[2 * i + k])
            # For j+k=2z+p, the unconstrained rounded j equals z+l.
            for p in (0, 1):
                l = ((p + 1) * d + b - c) // (2 * d)
                if l - p <= i - l:
                    best = max(
                        best,
                        quadratic(
                            n,
                            d,
                            e + f + d * p,
                            v + e * l + f * (p - l) + d * l * (p - l),
                            l - p,
                            i - l,
                            i + p,
                        ),
                    )
    return best


def score_inputs(rec, n):
    rows = pareto(rec["coeff"])
    w = weights(n)
    C = closure(rows, n)
    B = vector(rows, n)
    assert B == scalar(rows, n) == analytic(rows, n)
    S = tri_exact(rec["pairs"], n) if rec["length"] == 3 else None
    assert B >= C > 0 and (S is None or C >= S > 0)
    assert S is None or S >= rows[0][0] * w[0]
    return rows, C, B, S


def times(rec, n, reps, seed):
    rows, C, B, S = score_inputs(rec, n)

    def call(fn):
        return lambda: fn(pareto(rec["coeff"]), n)

    fns = {
        "closure": call(closure),
        "scalar": call(scalar),
        "vector": call(vector),
        "analytic": call(analytic),
    }
    if S is not None:
        fns["exact"] = lambda: tri_exact(rec["pairs"], n)
    expected = {"closure": C, "scalar": B, "vector": B, "analytic": B, "exact": S}
    repeats = {}
    records = {}
    for label, fn in fns.items():
        assert fn() == expected[label]
        start = perf_counter_ns()
        fn()
        per = max(200, perf_counter_ns() - start)
        repeats[label] = min(2500, max(1, int(2e6 / per)))
        records[label] = []
    order = list(fns)
    rng = random.Random(seed)
    for _ in range(reps):
        rng.shuffle(order)
        for label in order:
            fn = fns[label]
            count = repeats[label]
            start = perf_counter_ns()
            for k in range(count):
                ans = fn()
            records[label].append((perf_counter_ns() - start) / count)
            assert ans == expected[label]
    return dict(batch=repeats, per_call_ns=records)


def table(recs, timings):
    for index, rec in enumerate(recs):
        for n in GRID:
            rows, C, B, S = score_inputs(rec, n)
            tm = timings[index][str(n)]["per_call_ns"]
            common = median(rec["times_ns"]["common"])
            price = {name: median(obs) for name, obs in tm.items()}
            newer = price["closure"]
            old = min(price["scalar"], price["vector"], price["analytic"])
            count = rec["count"]
            local = max(x[0] for x in rows)
            eps = -2 * math.log(2e7) * math.log1p(-1 / n)
            unit = 200 / (eps * count) if count else None
            den = weights(n)[0]
            out = dict(
                length=rec["length"],
                dataset=rec["dataset"],
                variant=rec["variant"],
                n=n,
                count=count,
                local=local,
                epsilon=eps,
                ratio=B / C,
                equal=B == C,
                gain125=4 * B >= 5 * C,
                certified_exact=(C == S if S else C == local * den),
                C_over_S=C / S if S else "",
                B_over_S=B / S if S else "",
                C_over_local=(C / den) / local if local else "",
                B_mae_pct=unit * (B / den) if unit else "",
                C_mae_pct=unit * (C / den) if unit else "",
                S_mae_pct=unit * (S / den) if S and unit else "",
                common_ms=common / 1e6,
                closure_us=newer / 1e3,
                scalar_us=price["scalar"] / 1e3,
                vector_us=price["vector"] / 1e3,
                analytic_us=price["analytic"] / 1e3,
                old_over_new_kernel=old / newer,
                old_over_new_total=(common + old) / (common + newer),
                exact_tri_ms=(median(rec["times_ns"]["triangle"]) + price["exact"]) / 1e6
                if S
                else "",
            )
            yield out


def summarize(rr):
    for m in (3, 4):
        for n in GRID:
            group = [r for r in rr if r["length"] == m and r["n"] == n]
            assert len(group) == 12
            keys = ["ratio", "old_over_new_kernel", "old_over_new_total", "C_mae_pct", "B_mae_pct"]
            print(
                m,
                n,
                "eq",
                sum(r["equal"] for r in group),
                "cert",
                sum(r["certified_exact"] for r in group),
                "gain>=1.25",
                sum(r["gain125"] for r in group),
                {k: round(median(r[k] for r in group), 5) for k in keys},
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "cycle_counts.json")
    ap.add_argument("--timings", type=Path, default=ROOT / "cycle_timings.json")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--reps", type=int, default=9)
    args = ap.parse_args()
    recs = json.loads(args.data.read_text(encoding="utf8"))
    assert len(recs) == 24
    if args.benchmark:
        stamps = []
        for index, rec in enumerate(recs):
            stamps.append({str(n): times(rec, n, args.reps, 991 * index + n) for n in GRID})
        args.timings.write_text(json.dumps(stamps, indent=1) + "\n", encoding="utf8")
    stamps = json.loads(args.timings.read_text(encoding="utf8"))
    rr = list(table(recs, stamps))
    if args.out:
        with args.out.open("w", newline="", encoding="utf8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rr[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rr)
    else:
        with (ROOT / "cycle_scores.csv").open(encoding="utf8") as fp:
            assert list(csv.DictReader(fp)) == [{k: str(v) for k, v in r.items()} for r in rr]
    summarize(rr)
