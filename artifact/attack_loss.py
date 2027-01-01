"""Try to falsify the two ingredients of Theorem 6.2 independently.
Standard library. Exact integer inequalities also for half-integral exponents.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import product, combinations, combinations_with_replacement
from functools import lru_cache
import closure


def subs(s):
    a = tuple(s)
    return [frozenset(b) for j in range(len(a) + 1) for b in combinations(a, j)]


def union(E, C):
    return frozenset().union(*(E[i] for i in C))


@lru_cache(None)
def cover2(cols):
    # Enumerate candidate primal and dual weights in half units.
    # Matching feasible objective values certify optimality even without
    # assuming half integrality of either optimum.
    vs = sorted(frozenset().union(*cols))
    primal = min(
        sum(z)
        for z in product(range(3), repeat=len(cols))
        if all(sum(a for a, c in zip(z, cols) if v in c) >= 2 for v in vs)
    )
    dual = max(
        sum(z)
        for z in product(range(3), repeat=len(vs))
        if all(sum(a for a, v in zip(z, vs) if v in c) <= 2 for c in cols)
    )
    assert primal == dual, (cols, primal, dual)
    return primal


def rhos(E, C, fresh):
    x = (union(E, C) & fresh) - union(E, set(range(len(E))) - C)
    return {p: cover2(frozenset((E[i] & x) - E[p] for i in C - {p}) - {frozenset()}) for p in C}


def inequalities(E, priv, fresh, stats):
    # Construct admissible sets by deleting a possible LAST table.
    allsets = subs(priv)
    unions = {C: union(E, C) for C in allsets}
    r = {C: max(rhos(E, C, fresh).values()) for C in allsets if C}
    delta = 2 * (len(priv) - 1) - r[priv]
    restricted = sum(not ((E[i] & fresh) - union(E, set(range(len(E))) - {i})) for i in priv)
    assert (delta == 0) == (restricted <= 1)
    stats["policies"] += 1
    stats["fractional"] += int(any(x % 2 for x in r.values()))
    gamma = -100
    full = -100
    for C in allsets[1:]:
        for i in priv - C:
            assert r[C | {i}] <= r[C] + 2
            stats["extensions"] += 1
    for p in priv:
        family = {}
        for A in allsets:
            if p not in A:
                continue
            J = A - {p}
            if J and not any((J - {i}) in family and unions[A - {i}] != unions[A] for i in J):
                continue
            C = frozenset(i for i in priv if E[i] <= unions[A])
            family[J] = C
            score = 2 * len(J) - r[C]
            gamma = max(gamma, score)
            if C == priv:
                full = max(full, score)
        assert family == closure.family(E, priv, p)
    assert 0 <= gamma <= delta, (E, priv, fresh)
    if gamma > full:
        stats["proper_wins"] += 1
        if stats["proper_wins"] == 1:
            print("Only proper closures maximize", E, priv, fresh, F(gamma, 2), F(full, 2))


def profiles(E, priv, fresh, db, base, h):
    # Enumerate assignments, encode each row by its set of compatible assignments,
    # intersect feasible choices across relations. For each final witness set
    # retain its cheapest cost. This calculation uses no fractional covers.
    names = sorted(set().union(*E))
    domains = {v: range(base[v] + (h if v in fresh else 0)) for v in names}
    rows = [Counter() for _ in E]
    total = 0
    for a in product(*(domains[v] for v in names)):
        vals = dict(zip(names, a))
        rr = [tuple(vals[v] for v in sorted(e)) for e in E]
        if any(t not in db[i] for i, t in enumerate(rr) if i not in priv):
            continue
        for i, t in enumerate(rr):
            rows[i][t] |= 1 << total
        total += 1
    old = [sum(mask for t, mask in a.items() if t in db[i]) for i, a in enumerate(rows)]

    @lru_cache(None)
    def choices(i, keep):
        new = [v & keep for t, v in rows[i].items() if t not in db[i] and v & keep]
        current = old[i] & keep
        return [
            (current | sum(s), cost)
            for cost in range(min(h, len(new)) + 1)
            for s in combinations(new, cost)
            if current or cost
        ]

    out = {}
    for p in priv:
        states = {mask: 0 for mask in rows[p].values()}
        for i in sorted(priv - {p}, key=lambda j: len(rows[j])):
            nxt = {}
            for mask, c in states.items():
                for live, price in choices(i, mask):
                    if c + price < nxt.get(live, 10**9):
                        nxt[live] = c + price
            states = nxt
        profile = Counter()
        for mask, c in states.items():
            profile[c] = max(profile[c], mask.bit_count())
        out[p] = profile
    return out


def testdb(E, priv, fresh, db, base, h, q, stats):
    prof = profiles(E, priv, fresh, db, base, h)
    S = max([F(0)] + [q**c * n for row in prof.values() for c, n in row.items()])
    b = closure.solve([tuple(sorted(e)) for e in E], db, priv, q)
    assert S <= b["minimum"]
    assert max(p[0] for p in prof.values()) == b["local"]
    # Use every valid coefficient including those where the maximizing pivot
    # differs from the one that supplied the term. Use the uniform rounding
    # factor 2^|V| from the paper.
    terms = list(closure.terms([tuple(sorted(e)) for e in E], db, priv))
    gamma = -100
    for p, other, B, M in terms:
        for J, t in B.items():
            C = J | {p}
            exp = max(rhos(E, C, fresh).values())
            target = F(t, 2 ** len(base)) * q ** (h * len(J))
            assert S**2 >= target**2 * h**exp, (E, priv, C, h)
            stats["grids"] += 1
        for J, C in closure.family(E, priv, p).items():
            x = 2 * len(J) - max(rhos(E, C, fresh).values())
            gamma = max(x, gamma)
            assert (M[J] * (h * q**h) ** len(J)) ** 2 <= (
                S * 2 ** len(base) * q ** (-h * (len(C) - 1 - len(J)))
            ) ** 2 * F(h) ** x
    delta = 2 * (len(priv) - 1) - max(rhos(E, priv, fresh).values())
    c = 2 ** (len(base) + len(priv) - 1)
    assert b["residual"] ** 2 <= (c * S) ** 2 * h**delta
    assert b["minimum"] ** 2 <= (c * 4 ** (len(priv) - 1) * S) ** 2 * h**gamma
    stats["exact_scores"] += 1
    return S, b, prof


def run():
    stats = Counter()
    vars = frozenset("xyz")
    # Every multiset of at most four nonempty scopes using all three
    # variables, including repeated scopes, public tables and mixed policies.
    for k in range(1, 5):
        for E in combinations_with_replacement(subs(sorted(vars))[1:], k):
            if union(E, range(k)) != vars:
                continue
            for priv in subs(range(k))[1:]:
                for f in subs(sorted(vars)):
                    inequalities(E, priv, f, stats)
    for scopes in [
        ("p", "xy", "xz", "yz"),
        ("xy", "xz", "xt", "yz", "yt", "zt"),
        ("x", "y", "z", "xt", "yt", "zt"),
        ("xy", "xz", "yz", "t", "yt", "zt"),
    ]:
        E = list(map(frozenset, scopes))
        for priv in subs(range(len(E)))[1:]:
            for f in subs("xyzt" if "p" not in scopes else "pxyz"):
                inequalities(E, priv, f, stats)
    print("Structural checks", dict(stats), flush=True)
    settings = [(1, F(1, 100)), (1, F(1, 2)), (2, F(3, 5)), (2, F(2, 3))]
    for scopes, public in [
        (("x", "x"), ()),
        (("x", "xy", "y"), ()),
        (("x", "xy", "y"), (1,)),
        (("x", "y", "xz", "yz"), ()),
        (("xy", "xz", "yz"), ()),
        (("x", "x", "xy", "z"), (1,)),
        (("xy", "yz", "zt", "tx"), ()),
        (("p", "xy", "xz", "yz"), ()),
    ]:
        E = [frozenset(e) for e in scopes]
        priv = frozenset(range(len(E))) - set(public)
        V = sorted(union(E, range(len(E))))
        for fresh in subs(V):
            for active in subs(range(len(E))):
                db = [{(0,) * len(e)} if i in active else set() for i, e in enumerate(E)]
                for h, q in settings:
                    testdb(E, priv, fresh, db, dict.fromkeys(V, 1), h, q, stats)
        # Deliberate stress cases with a wider outside product.
        for C in subs(sorted(priv))[1:]:
            U = union(E, C)
            if any(E[i] <= U for i in priv - C):
                continue
            base = {v: 1 if v in U else 2 for v in V}
            db = [
                set() if i in C else set(product(*(range(base[v]) for v in sorted(e))))
                for i, e in enumerate(E)
            ]
            for h, q in settings:
                testdb(E, priv, frozenset(V), db, base, h, q, stats)
    print("All checks", dict(stats))
    # Negative controls, each intentionally changes an assumption.
    q = F(1, 100)
    S, b, _ = testdb(
        [frozenset("x")] * 2,
        frozenset({0, 1}),
        frozenset("x"),
        [set(), set()],
        {"x": 1},
        1,
        q,
        Counter(),
    )
    assert S == q and b["closure"] == 1 and b["minimum"] == q
    print("Using M alone when h=1 gives M/S =", b["closure"] / S)
    E = [frozenset(e) for e in ["x", "xy", "y"]]
    r = rhos(E, frozenset(range(3)), frozenset("xy"))
    assert r == {0: 2, 1: 0, 2: 2}
    S, b, prof = testdb(
        E,
        frozenset(range(3)),
        frozenset("xy"),
        [set()] * 3,
        {"x": 1, "y": 1},
        4,
        F(4, 5),
        Counter(),
    )
    assert max(prof[1].values()) == 1 and max(prof[0].values()) == 4
    print("Pin the middle instead of an end. Maximum witness counts at cap 4", 1, 4)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    run()
