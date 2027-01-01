"""Reference exact solver for two keys (fresh domains, one-step replacements).
This is for small cases. Large-instance certificates use certify.py instead.
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict
from itertools import accumulate, islice
from fractions import Fraction as Q
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from terminal import terminal, per_part


def endpoint(R, S, T, q, h):
    # Pin F. Any new (x,y) can be implemented by moving order y to x.
    # Keep only the best discounted value for each budget and terminal key.
    keys = defaultdict(set)
    adj = defaultdict(set)
    d = Counter(z for z, b in T)
    for x, y in R:
        keys[x].add(y)
    for y, z in S:
        adj[y].add(z)
    cap = 2 * h
    orders = set(adj) | {y for x, y in R} | {object() for _ in range(cap)}
    parts = set(d) | {z for y, z in S} | {object()}
    choices = {frozenset(r) for r in keys.values()} | {frozenset()}
    best = Q(0)
    for u in range(h + 1):
        for z0 in parts if u else [None]:
            dd = d.copy()
            if u:
                dd[z0] += u
            rankings = sorted(dd, key=dd.get, reverse=True)
            options = {}
            for y in orders:
                base = sum(dd[z] for z in adj[y])
                gain = islice((dd[z] for z in rankings if z not in adj[y]), cap)
                options[y] = list(accumulate(gain, initial=base))
            for owned in choices:
                dp = [0] * (cap + 1)
                for y, v in options.items():
                    skip = int(y not in owned)
                    nxt = dp.copy()
                    for t, n in enumerate(v):
                        for k in range(t + skip, cap + 1):
                            nxt[k] = max(nxt[k], dp[k - t - skip] + n)
                    dp = nxt
                best = max(best, max(n * q ** (u + k) for k, n in enumerate(dp)))
    return best


def right(S, T, q, h):
    d = Counter(z for z, b in T)
    adj = defaultdict(set)
    for y, z in S:
        adj[y].add(z)
    best = 0
    for zs in [*adj.values(), set()]:
        base = sum(d[z] for z in zs)
        missing = sorted((d[z] for z in d if z not in zs), reverse=True)
        for t in range(h + 1):
            if t:
                base += missing[t - 1] if t <= len(missing) else 0
            for u in range(h + 1):
                best = max(best, (base + (u if zs or t else 0)) * q ** (t + u))
    return best


def join_cost(F, R):
    if not F or not R:
        return int(not F) + int(not R)
    return int(not ({x for a, x in F} & {x for x, y in R}))


def solve(db, q):
    """Return exact sensitivity and the best value by pivot in table order."""
    if not isinstance(q, Q) or not 0 < q < 1:
        raise ValueError("Use a rational q between zero and one")
    F, R, S, T = db
    if len({x for a, x in F}) != len(F) or len({y for x, y in R}) != len(R):
        raise ValueError("Initial database violates a key")
    h = (q.denominator - 1) // (q.denominator - q.numerator)
    d = max(Counter(z for z, b in T).values(), default=0)
    by_pivot = [
        endpoint(R, S, T, q, h),
        q ** int(not F) * right(S, T, q, h),
        max((d + u) * q ** (join_cost(F, R) + u) for u in range(h + 1)),
        terminal(db, q),
    ]
    return max(by_pivot), by_pivot


def finite_check():
    """Cross-check every keyed start with pivot-wise distances on the finite graph.
    F-only values use the unrestricted edge graph from tiny.py. Bound terminal
    degrees by the two available b names, instead of fresh-domain concentration.
    """
    import tiny
    from itertools import product

    g = tiny.graph(True)
    fonly = tiny.graph(False)
    states = [s for s in product(range(4), range(16), range(16), range(16)) if tiny.keyed(s[1])]
    assert len(states) == len(g[0])

    @lru_cache(None)
    def pairs(m):
        return frozenset((i // 2, i % 2) for i in range(4) if m >> i & 1)

    @lru_cache(None)
    def right_finite(s, t):
        # Subset insertions only. Tables carry no constraints on S and T.
        values = []
        for v, w in product(range(16), repeat=2):
            if v & s != s or w & t != t:
                continue
            D = Counter(z for z, b in pairs(w))
            W = max(sum(D[z] for yy, z in pairs(v) if y == yy) for y in range(2))
            values.append(((v ^ s).bit_count() + (w ^ t).bit_count(), W))
        return values

    @lru_cache(None)
    def prof(f, r, s):
        F = {(0, x) for x in range(2) if f >> x & 1}
        return [
            max(v)
            for v in zip(
                *(per_part(F, pairs(r), pairs(s), z, 8, (range(2), range(2))) for z in range(2))
            )
        ]

    cases = 0
    for u, v in [(1, 3), (2, 3), (9, 10), (39, 40)]:
        wt = [u**j * v ** (17 - j) for j in range(18)]
        truth = tiny.discount(g, u, v)
        fp = tiny.discount(fonly, u, v)
        for ix, (f, r, s, t) in enumerate(states):
            mask = ((f * 16 + r) * 16 + s) * 16 + t
            assert truth[ix] >= fp[mask]
            D = max(Counter(z for z, b in pairs(t)).values(), default=0)
            cost = join_cost({(0, x) for x in range(2) if f >> x & 1}, pairs(r))
            scores = [
                fp[mask],
                max(wt[k + int(not f)] * value for k, value in right_finite(s, t)),
                max((D + i) * wt[cost + i] for i in range(3 - D)),
                max(n * wt[k] for k, n in enumerate(prof(f, r, s))),
            ]
            assert max(scores) == truth[ix], (f, r, s, t, u, v, scores, truth[ix])
            cases += 1
    print("Finite keyed graph against four-pivot decomposition", cases)


def test_fresh():
    from random import Random

    rng = Random(911)
    tables = []
    for i in range(48):
        f = {(0, k) for k in range(2) if rng.randrange(2)}
        r = {(rng.randrange(2), i) for i in range(3)}
        s = {(i, j) for i in range(3) for j in range(3) if rng.randrange(2)}
        t = {(i, j) for i in range(3) for j in range(3) if rng.randrange(2)}
        tables.append((f, r, s, t))
    n = matches = 0
    for db in tables:
        f, r, s, t = db
        D = Counter(z for z, b in t)
        E = Counter(z for y, z in s)
        W = Counter()
        for y, z in s:
            W[y] += D[z]
        X = max(sum(W[y] for x, y in r if x == j) for j in range(2))
        for q in [Q(1, 2), Q(2, 3), Q(3, 4)]:
            value, parts = solve(db, q)
            n += 1
            if X >= max([1, *D.values(), *E.values()]):
                assert value == parts[0]
                matches += 1
    print("Fresh runs", n, "eligible endpoint agreements", matches)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    finite_check()
    test_fresh()
