"""Enumerate shortest obstructions with all ties for two small families.
The 4-atom sweep is exhaustive up to permutations of relation labels.
The 5-atom sweep holds the central example fixed and adds every one-atom extension.
"""

from itertools import product, combinations_with_replacement, permutations
from collections import Counter
import mixed


def check(edges, priv, fresh, stats):
    stats["schemas"] += 1
    V = set().union(*edges)
    use = Counter(x for e in edges for x in e)
    restricted = {i for i in priv if all(v not in fresh or use[v] > 1 for v in edges[i])}
    adj = {(x, y) for e in edges for x, y in permutations(e, 2)}
    candidates = []
    for p, a, b in permutations(sorted(priv), 3):
        if a > b or a not in restricted or b not in restricted:
            continue
        avoid = edges[p] | (edges[a] & edges[b])
        U = edges[p] | edges[a] | edges[b]
        for x, y in product(edges[a] - avoid, edges[b] - avoid):
            remaining = V - avoid - {x, y}
            for length in range(len(remaining) + 1):
                for mid in permutations(remaining, length):
                    path = (x,) + mid + (y,)
                    if all(pair in adj for pair in zip(path, path[1:])):
                        candidates.append(((length, len(U)), p, a, b, path))
    assert mixed.decompose(edges, priv, fresh) == (not candidates)
    answer, choice = mixed.classify(edges, priv, fresh)
    assert (answer == "hard") == bool(candidates)
    if not candidates:
        return
    best = min(candidates)[0]
    assert (best, *choice) in candidates
    stats["hard"] += 1
    for size, p, a, b, path in candidates:
        if size != best:
            continue
        stats["ties_including_first"] += 1
        U = edges[p] | edges[a] | edges[b]
        inside = set(path[1:-1])
        W = V - U - inside
        assert not U & inside and all(not edges[i] & inside for i in restricted)
        assert all(not edges[i] & inside or edges[i] & fresh & W for i in priv)
        if inside:
            stats["interior"] += 1
        if any(edges[i] & inside for i in priv):
            stats["editable_interior"] += 1
        for i in priv - {p, a, b}:
            if edges[i] & W:
                continue
            assert edges[i] <= U
            x, y = path[0], path[-1]
            if {x, y} <= edges[i]:
                stats["both"] += 1
                continue
            drop = a if x in edges[i] else b if y in edges[i] else p
            assert edges[i] | set().union(*(edges[k] for k in {p, a, b} - {drop})) == U


def subs(chars):
    return [set(x for i, x in enumerate(chars) if m >> i & 1) for m in range(1 << len(chars))]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    a = Counter()
    vals = subs("pxy")
    for items in combinations_with_replacement(list(product(vals[1:], (0, 1))), 4):
        edges = [e for e, flag in items]
        priv = {i for i, (_, flag) in enumerate(items) if flag}
        if not priv or set().union(*edges) != vals[-1]:
            continue
        for fresh in vals:
            check(edges, priv, fresh, a)
    print("All four labeled atoms up to reordering on three variables", dict(a))
    b = Counter()
    vals = subs("pxmyz")
    # p, x, y and xmz fixed. Each of xmz and the last relation can be public.
    for extra in vals[1:]:
        edges = [set(x) for x in ("p", "x", "y", "xmz")] + [extra]
        for opt in subs("34"):
            for fresh in vals:
                if fresh <= set().union(*edges):
                    check(edges, {0, 1, 2} | set(map(int, opt)), fresh, b)
    print("Five-atom extensions", dict(b))
