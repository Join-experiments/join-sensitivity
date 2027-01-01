"""Exact smooth sensitivity for a path of four distinct set relations, unrestricted domains.
All tables are mutable. Running one process needs only the Python standard library.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import accumulate, chain, repeat, islice
from heapq import nlargest


def reverse(table):
    return {(b, a) for a, b in table}


def by_first(table):
    out = defaultdict(set)
    for x, y in table:
        out[x].add(y)
    return dict(out)


def prefix(xs):
    return list(accumulate(xs, initial=0))


LIMITS = {
    "wedge_visits": 40_000_000,
    "stored_counts": 8_000_000,
    "bonus_keys": 1_000_000,
    "dp_rows": 2_000_000,
    "dp_cells": 40_000_000,
}


class WorkLimit(Exception):
    def __init__(self, name, ops, attempted):
        super().__init__(name)
        self.ops = dict(ops)
        self.attempted = attempted


class ScoreError(ArithmeticError):
    pass


def solve(db, q, prune=True, limits=False, monotone=False):
    """Pass monotone=True to replace the quadratic per-order merge with SMAWK."""
    if monotone:
        from path_merge import merge
    if not isinstance(q, Fraction) or not 0 < q < 1:
        raise ValueError("q must be a Fraction strictly between 0 and 1")
    m, n = q.numerator, q.denominator
    h = (n - 1) // (n - m)
    cap = 2 * h
    mult = [m**i * n ** (3 * h - i) for i in range(3 * h + 1)]
    denom = mult[0]
    best = rs = local = relax = 0
    ops = Counter()

    def charge(name, amount):
        attempted = ops[name] + amount
        if limits and attempted > LIMITS[name]:
            raise WorkLimit(name, ops, attempted)
        ops[name] = attempted

    work = []
    for F, R, S, T in [db, [reverse(x) for x in reversed(db)]]:
        # F(a,x), R(x,y), S(y,z), T(z,b)
        nx = by_first(R)
        ny = by_first(S)
        d = Counter(z for z, _ in T)
        A = max(Counter(x for _, x in F).values(), default=0)
        D = max(d.values(), default=0)
        w = {y: sum(d[z] for z in Z) for y, Z in ny.items()}
        W = max(w.values(), default=0)
        by_weight = sorted(w, key=w.get, reverse=True)
        activeZ = set(d) | {z for _, z in S}
        # Distinct spare y values suffice for every newly selected row.
        fresh = [object() for _ in range(cap)]
        rows = list(ny) + fresh
        eZ = object()
        zs = list(activeZ) + [eZ]
        # Inner pivot R. Select missing S neighbors with greatest T degrees.
        descending = sorted(d, key=d.get, reverse=True)
        inner = [0] * (h + 1)
        for y, Z in chain(ny.items(), [(None, set())]):
            top = list(islice((d[z] for z in descending if z not in Z), h))
            for t, v in enumerate(prefix(top + [0] * (h - len(top)))):
                inner[t] = max(inner[t], w.get(y, 0) + v)
        # Outer pivot F. c_x is the maximum two-step multiplicity.
        H = C = 0
        # If two x values have identical rows they produce identical subproblems.
        for Y in {frozenset(vals) for vals in nx.values()} | {frozenset()}:
            base = sum(w.get(y, 0) for y in Y)
            charge("wedge_visits", sum(len(ny.get(y, ())) for y in Y))
            cnt = Counter(z for y in Y for z in ny.get(y, ()))
            cx = max(cnt.values(), default=0)
            charge("stored_counts", len(cnt))
            H = max(H, base)
            C = max(C, cx)
            gains = prefix(
                nlargest(
                    cap,
                    chain(islice((w[y] for y in by_weight if y not in Y), cap), repeat(D, cap)),
                )
            )

            # Each insertion into R or S can create at most one additional
            # y for a given z. T changes can use only those y.
            def upper(u, c, base=base, gains=gains):
                return max((base + gains[l] + u * (c + l)) * mult[l + u] for l in range(cap + 1))

            jobs = sorted(((upper(u, cx), u) for u in range(h + 1)), reverse=True)
            relax = max(relax, jobs[0][0])
            work.append((jobs, Y, rows, zs, ny, d, cnt, w, upper))
        local = max(local, H, A * W)
        for s in range(h + 1):
            for t in range(h + 1):
                for u in range(h + 1):
                    mul = mult[s + t + u]
                    # s is F edits for inner pivot, R edits for outer.
                    exact = (A + s) * (inner[t] + (u if S or t else 0))
                    best = max(best, mul * exact)
                    # Dong & Yi's subset expansion, Eqs. 14-16.
                    outer = (
                        H
                        + s * W
                        + t * D * bool(R)
                        + u * C
                        + s * t * D
                        + s * u * bool(S)
                        + t * u * bool(R)
                        + s * t * u
                    )
                    middle = (A + s) * (W + t * D + u * bool(S) + t * u)
                    rs = max(rs, mul * outer, mul * middle)
    best = max(best, local * denom)
    relax = max(relax, best)
    for jobs, Y, rows, zs, ny, d, cnt, w, upper in sorted(work, key=lambda rec: -rec[0][0][0]):
        for bound, u in jobs:
            ops["row_budgets"] += 1
            if prune and bound <= best:
                continue
            for z0 in sorted(zs, key=lambda z: -cnt[z]) if u else [None]:
                charge("bonus_keys", 1)
                if prune and upper(u, cnt[z0]) <= best:
                    continue
                ops["dp_runs"] += 1
                charge("dp_rows", len(Y) + len(rows))
                deg = d.copy()
                if u:
                    deg[z0] += u
                order = sorted(deg, key=deg.get, reverse=True)
                dp = [0] * (cap + 1)
                # An absent y costs 1 R edit before it can earn any weight.
                for y in chain(Y, (j for j in rows if j not in Y)):
                    Z = ny.get(y, ())
                    price = int(y not in Y)
                    init = w.get(y, 0) + u * (z0 in Z)
                    top = list(
                        islice((deg[z] for z in order if z not in Z and deg[z]), cap + 1 - price)
                    )
                    if not init and not top:
                        continue
                    prefs = prefix(top)[: cap + 1 - price]
                    if monotone:
                        dp = merge(dp, price, init, prefs, lambda: charge("dp_cells", 1))
                        continue
                    new = dp[:] if price else [0] * (cap + 1)
                    for t, v in enumerate(prefs):
                        gain = init + v
                        p = t + price
                        charge("dp_cells", cap + 1 - p)
                        for l in range(p, cap + 1):
                            if dp[l - p] + gain > new[l]:
                                new[l] = dp[l - p] + gain
                    dp = new
                best = max(best, max(v * mult[l + u] for l, v in enumerate(dp)))
    if not local * denom <= best <= rs or best > relax:
        raise ScoreError(
            f"local={local}, exact={Fraction(best, denom)}, "
            f"residual={Fraction(rs, denom)}, search={Fraction(relax, denom)}"
        )
    return dict(
        local=local,
        exact=Fraction(best, denom),
        residual=Fraction(rs, denom),
        search_bound=Fraction(relax, denom),
        ops=dict(ops),
    )
