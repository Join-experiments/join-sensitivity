"""Try to violate Lemma 4.3 by counting actual assignments, not the pivot-case bounds.
Section 8.4 counts the 11 templates in main() and excludes the negative controls.
"""

from itertools import product, combinations
from collections import Counter, defaultdict
from math import prod
import mixed

# The first three labels name the intended P,A,B. The next ones support
# consecutive path edges. Each template is checked for minimum length and union.
# A mark selects one particular anchor. '*' is the untouched set, '#' a fresh value.
M = "@"
REST = "*"
NEW = "#"
stats = Counter()


def check(scopes, path, pub, edges, k, n=2, marks=1, control=False, full=False):
    E = list(map(set, scopes))
    V = set().union(*E)
    priv = set(range(len(E))) - set(pub)
    ell = len(path) - 1
    U = set().union(*E[:3])
    W = V - U - set(path)
    assert len(W) <= 1
    assert not any(i in E[0] for i in path)
    assert not E[1] & E[2] & set(path)
    assert path[0] == "x" and path[-1] == "y"
    assert all(set(path[i : i + 2]) <= E[3 + i] for i in range(ell))
    label, (p, a, b, shortest) = mixed.classify(E, priv, V)
    assert label == "hard"
    minimum = (len(shortest), len(E[p] | E[a] | E[b]))
    if control:
        assert minimum < (len(path), len(U))
    else:
        assert minimum == (len(path), len(U)), (scopes, pub, minimum, (p, a, b, shortest))
        assert {1, 2} <= mixed.restricted(E, priv, V)
    h = 2 * k
    K = (len(E) - 1) * h
    limit = K if full else h
    N = 10 * (K + 2) ** 3
    D = 1000 * 2 ** len(W) * (N + K + 2) ** (ell + 4)
    unit = D ** len(W)
    pos = any(
        all((x, y) in edges for x in A for y in B)
        for A in combinations(range(n), k)
        for B in combinations(range(n), k)
    )
    names = sorted(V)
    pal = {
        v: (
            [*range(n), *[M + str(i) for i in range(marks)], REST, NEW]
            if v in path
            else [0, REST, NEW]
            if v in W
            else [0, NEW]
        )
        for v in V
    }

    def anchor(x):
        return x == REST or str(x).startswith(M)

    def old(i, r):
        if i == 0 or NEW in r:
            return False
        if i in (1, 2):
            return anchor(r[scopes[i].index("x" if i == 1 else "y")])
        if 3 <= i < 3 + ell:
            j = i - 3
            l, r = (r[scopes[i].index(v)] for v in path[j : j + 2])
            if j < ell - 1:
                return l == r
            return (anchor(l) != anchor(r)) or (l, r) in edges
        return True

    # Project each complete assignment. Its support is exactly the set of
    # initially absent nonpivot rows needed to realize it. Aggregate only
    # untouched anchor values and untouched outside values, never paid rows.
    groups = defaultdict(Counter)
    projections = defaultdict(lambda: defaultdict(dict))
    for values in product(*(pal[v] for v in names)):
        x = dict(zip(names, values))
        rows = [tuple(x[v] for v in scope) for scope in scopes]
        missing = {i for i, r in enumerate(rows) if not old(i, r)}
        if missing - priv:
            continue
        if any(REST in rows[i] for i in missing):
            continue
        # Interior values in the untouched class must be copied all the way
        # from x, or a paid link would have to mention an untouched value.
        if REST in [x[v] for v in path[1:-1]]:
            assert all(x[v] == REST for v in path[:-1])
        mult = prod(N - marks for v in "xy" if x[v] == REST) * prod(
            D - 1 for v in W if x[v] == REST
        )
        for j in priv:
            if REST in rows[j]:
                continue
            need = frozenset((i, rows[i]) for i in missing - {j})
            if len(need) > limit:
                continue
            exc = bool(W & E[j] or any(W & E[i] for i, r in need))
            groups[j, rows[j]][need, exc] += mult
            if not exc:
                key = tuple(x[v] for v in sorted(U))
                projections[j, rows[j]][need][key] = prod(N - marks for v in "xy" if x[v] == REST)
    # Each productive plan can be reduced to the union of the supports of
    # all its witnesses. Enumerate all such unions up to the indicated limit.
    # Removing dead rows leaves the counts unchanged. The RHS increases
    # with cost, including the one-unit subtraction at d=h.
    best = 0
    for (j, row), patterns in groups.items():
        plans = {frozenset()}
        for req in set(s for s, e in patterns):
            plans.update(
                [
                    s | req
                    for s in plans
                    if len(s | req) <= limit
                    and (not full or max(Counter(i for i, r in s | req).values(), default=0) <= h)
                ]
            )
        for plan in plans:
            d = len(plan)
            ordinary = exception = 0
            assignments = {}
            for (needed, ex), count in patterns.items():
                if needed <= plan:
                    if ex:
                        exception += count
                    else:
                        ordinary += count
                        assignments.update(projections[j, row][needed])
            r = sum(assignments.values())
            assert ordinary <= r * unit
            if control:
                best = max(best, ordinary)
                continue
            stats["plans"] += 1
            if d == h:
                stats["at_h"] += 1
            if d > h:
                stats["above_h"] += 1
            if exception:
                stats["with_exceptions"] += 1
            if j != 0 and ordinary:
                stats["productive_rivals"] += 1
            assert exception * 2000 < unit
            assert r <= d * N + d * d // 4 - int(d == h and not pos)
            assert ordinary <= unit * (d * N + d * d // 4 - int(d == h and not pos)), (
                scopes,
                edges,
                j,
                row,
                plan,
            )
            lhs = (ordinary + exception) * (2 * h - 1) ** d * (2 * h + 1) ** (limit - d)
            rhs = unit * (h * N + k * k) * (2 * h - 1) ** h * (2 * h + 1) ** (limit - h)
            if not pos:
                assert lhs * 10 * h * N <= rhs * (10 * h * N - 1)
            if d == h and not pos and ordinary == unit * (d * N + k * k - 1):
                stats["sharp_deficits"] += 1
            best = max(best, lhs)
    if control:
        assert best > unit * (h * N + k * k)
        print(
            "Removing minimum-union rule breaks the bound. Count",
            best,
            "vs",
            unit * (h * N + k * k),
        )
    else:
        assert (
            best >= unit * (h * N + k * k) * (2 * h - 1) ** h * (2 * h + 1) ** (limit - h)
        ) == pos
        stats["instances"] += 1


def main():
    templates = [
        (["p", "x", "y", "xy"], "xy", ()),
        (["p", "x", "y", "xy"], "xy", (3,)),
        (["p", "xa", "yb", "xy", "xa", "yb"], "xy", ()),
        (["pa", "xa", "yb", "xy", "yb", "a"], "xy", (5,)),
        (["a", "xa", "ya", "xy", "x", "y"], "xy", ()),
        (["p", "x", "y", "xy", "p"], "xy", ()),
        (["p", "x", "y", "xm", "my"], "xmy", (3, 4)),
        (["p", "x", "y", "xmw", "my"], "xmy", (4,)),
        (["p", "x", "y", "xyw", "xy"], "xy", ()),
        (["p", "x", "y", "xm", "mn", "ny"], "xmny", (3, 4, 5)),
        (["a", "xa", "ya", "xy", "a"], "xy", ()),
    ]
    for e, path, pub in templates:
        for k in (1, 2):
            for mask in range(16):
                edges = {(i, j) for i in range(2) for j in range(2) if mask >> (2 * i + j) & 1}
                check(e, path, pub, edges, k, full=(len(e) == 4))
    print("Positive tests", dict(stats))
    # P(p,u) empty, J(u) fixed at a base value. A pivot at J can vary p
    # when the larger, nonminimum union was mistakenly used. Use a three-
    # value p palette by adding the second off-base alternative below in
    # an independent, explicit product computation.
    h = 6
    N = 10 * (4 * h + 2) ** 3
    count = sum(N for p in range(3) for left in range(3))
    assert count == 9 * N > h * N + 9
    print(
        "Three P rows, three selected left vertices and no original edges", count, ">", h * N + 9
    )
    # Two nonpivot P rows and four endpoint rows already violate the lemma.
    check(["pu", "x", "y", "xy", "u"], "xy", (), set(), 3, n=3, control=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    main()
