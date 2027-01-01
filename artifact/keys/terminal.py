"""Budget profile for the T pivot in the two-key model. Standard library only.
Use terminal(db, Fraction(...)) on arbitrary four-table sets with fresh domains.
The default entry point tests a finite-domain specialization against all legal
databases in tiny.py. No model-specific sufficient condition is used.
"""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import product


def per_part(F, R, S, z, cap, finite=None):
    # Each group stores the number of orders already linked to z and the total.
    f = {x for a, x in F}
    owners = {y: x for x, y in R}
    assert len(f) == len(F) and len(owners) == len(R)
    linked = {y for y, j in S if j == z}
    fresh = object()
    if finite:
        customers, orders = map(set, finite)
    else:
        customers = f | set(owners.values()) | {fresh}
        orders = set(owners) | linked | {object() for _ in range(cap)}
    groups = defaultdict(list)
    empty = object()
    for y in orders:
        groups[owners.get(y, empty)].append(int(y not in linked))
    scores = {(0, False): 0}
    for x in list(customers) + [empty]:
        options = []
        for active in [False] if x is empty else [True] if x in f else [False, True]:
            cost = int(active and x not in f)
            options.append((cost, active, 0))
            # Every selected order contributes one, so sorted costs suffice.
            for count, add in enumerate(sorted(groups[x]), 1):
                cost += add + int(not active)
                if cost > cap:
                    break
                options.append((cost, active, count))
        nxt = {}
        for (a, b), v in scores.items():
            for cost, act, n in options:
                key = a + cost, b or act
                if key[0] <= cap:
                    nxt[key] = max(nxt.get(key, 0), v + n)
        scores = nxt
    best = 0
    out = []
    for j in range(cap + 1):
        best = max(best, scores.get((j, True), 0))
        out.append(best)
    return out


def terminal(db, q):
    if not isinstance(q, Q) or not 0 < q < 1:
        raise ValueError("q must be rational in (0,1)")
    f, r, s, t = db
    h = (q.denominator - 1) // (q.denominator - q.numerator)
    cap = 3 * h
    return max(
        q**j * v
        for z in {z for y, z in s} | {object()}
        for j, v in enumerate(per_part(f, r, s, z, cap))
    )


def check():
    import tiny

    # T affects neither feasibility nor a T-pivot marginal, so enumerate all
    # 576 projected F,R,S states and compare with the actual T-neighbor changes.
    states = [(f, r, s, 0) for f, r, s in product(range(4), range(16), range(16)) if tiny.keyed(r)]
    ix = {s: i for i, s in enumerate(states)}
    adj = []
    local = []
    dp = []
    for state in states:
        f, r, s, _ = state
        adj.append(
            [
                ix[a]
                for j in range(3)
                for mask in tiny.moves(state[j], 2 if j == 0 else 4)
                for a in [state[:j] + (mask,) + state[j + 1 :]]
                if a in ix
            ]
        )
        local.append(max(tiny.stats((f, r, s, m))[0] for m in tiny.moves(0, 4)))

        def pairs(mask):
            return {(i // 2, i % 2) for i in range(4) if mask >> i & 1}

        fs = {(0, x) for x in range(2) if f >> x & 1}
        dp.append(
            [
                max(values)
                for values in zip(
                    *(
                        per_part(fs, pairs(r), pairs(s), z, 8, (range(2), range(2)))
                        for z in range(2)
                    )
                )
            ]
        )
    actual = local
    for cost in range(9):
        assert actual == [a[cost] for a in dp]
        actual = [
            max([actual[i]] + [actual[j] for j in vertices]) for i, vertices in enumerate(adj)
        ]
    print(len(states), "F,R,S states, nine exact at-most budgets each")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    check()
