"""Exact rational brackets for fresh four-table sensitivity. Standard library only."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import accumulate, chain, islice, repeat
from random import Random

GRID = (10, 20, 40, 80, 160, 320)


def groups(rel):
    g = defaultdict(set)
    for a, b in rel:
        g[a].add(b)
    return dict(g)


def prefix(seq):
    return list(accumulate(seq, initial=0))


def prepare(db, hmax):
    """One orientation. Compress end bounds by equal slope, independently per cost."""
    F, R, S, T = db
    a = max(Counter(x for _, x in F).values(), default=0)
    d = Counter(z for z, _ in T)
    D = max(d.values(), default=0)
    Z = groups(S)
    w = {y: sum(d[z] for z in row) for y, row in Z.items()}
    W = max(w.values(), default=0)
    heavy = sorted(d, key=d.get, reverse=True)
    inner = [0] * (hmax + 1)
    for y, row in chain(Z.items(), [(None, set())]):
        prof = prefix(islice((d[z] for z in heavy if z not in row), hmax))
        for t in range(hmax + 1):
            inner[t] = max(inner[t], w.get(y, 0) + prof[min(t, len(prof) - 1)])
    # l -> slope -> best intercept
    outer = [{} for _ in range(2 * hmax + 1)]
    attain = [{} for _ in range(hmax + 1)]
    keys = sorted(w, key=w.get, reverse=True)
    H = C = 0
    for Y in {frozenset(v) for v in groups(R).values()} | {frozenset()}:
        base = sum(w.get(y, 0) for y in Y)
        cnt = Counter(z for y in Y for z in Z.get(y, ()))
        c = max(cnt.values(), default=0)
        H, C = max(H, base), max(C, c)
        missing = list(islice((w[y] for y in keys if y not in Y), 2 * hmax))
        # For an upper bound replace missing gains smaller than D by D.
        gains = prefix(max(v, D) for v in islice(chain(missing, repeat(D)), 2 * hmax))
        for l, row in enumerate(outer):
            row[c + l] = max(row.get(c + l, 0), base + gains[l])
        # Feasible: add best missing R keys and concentrate T at an old maximizer.
        real = prefix(islice(chain(missing, repeat(0)), hmax))
        for s, row in enumerate(attain):
            row[c] = max(row.get(c, 0), base + real[s])
    return a, D, W, H, C, bool(R), bool(S), inner, outer, attain


def solve_grid(db, denominators=GRID):
    """Discount q = (n-1)/n. All branches use a common exact denominator."""
    if min(denominators) < 2:
        raise ValueError("Denominators must be at least two")
    rev = [{(b, a) for a, b in r} for r in reversed(db)]
    directions = [prepare(r, max(denominators) - 1) for r in (db, rev)]
    result = []
    for n in denominators:
        h = n - 1
        mult = [(n - 1) ** j * n ** (3 * h - j) for j in range(3 * h + 1)]

        def best_u(base, slope, cost):
            u = max(0, h - base // slope) if slope else 0
            return (base + u * slope) * mult[cost + u]

        lo = up = B = L = 0
        for A, D, W, H, C, R, S, inner, outer, attain in directions:
            L = max(L, H, A * W)
            for s in range(h + 1):
                for t in range(h + 1):
                    # Inner is exact. For the two residual polynomials, maximize
                    # last coordinate in constant arithmetic time.
                    val = best_u((A + s) * inner[t], (A + s) * int(S or t > 0), s + t)
                    lo = max(lo, val)
                    up = max(up, val)
                    B = max(
                        B,
                        best_u((A + s) * (W + t * D), (A + s) * (S + t), s + t),
                        best_u(
                            H + s * W + t * D * R + s * t * D, C + s * S + t * R + s * t, s + t
                        ),
                    )
            for l in range(2 * h + 1):
                up = max(up, max(best_u(v, c, l) for c, v in outer[l].items()))
            for s in range(h + 1):
                lo = max(lo, max(best_u(v, c, s) for c, v in attain[s].items()))
        up = min(B, up)
        if not L * mult[0] <= lo <= up <= B:
            raise AssertionError((L, lo, up, B))
        result.append((n, L, *(Fraction(z, mult[0]) for z in (lo, up, B))))
    return result


def test():
    from path4 import solve

    rng = Random(20261216)
    cells = 0
    for i in range(128):
        probs = [rng.random() if rng.randrange(5) else 0 for _ in range(4)]
        db = [{(a, b) for a in range(4) for b in range(4) if rng.random() < p} for p in probs]
        for n, L, lo, up, B in solve_grid(db, (2, 3, 4, 6)):
            actual = solve(db, Fraction(n - 1, n), prune=False)
            if not (
                L == actual["local"] and lo <= actual["exact"] <= up and B == actual["residual"]
            ):
                raise AssertionError((db, n, L, lo, up, B, actual))
            cells += 1
    print(cells, "brackets and residual optima matched the unpruned solver")


if __name__ == "__main__":
    test()
