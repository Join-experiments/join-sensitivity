"""Exact finite tests for Prop. 6.1, including the one-unit coefficient charge.
No external packages. Domains are {0,1} throughout. Labels retain their indices.
"""

from itertools import product
from math import prod
import closure


def run(scopes, private):
    names = sorted(set("".join(scopes)))
    index = {x: i for i, x in enumerate(names)}
    vectors = list(product(range(2), repeat=len(names)))
    projections = [[tuple(t[index[x]] for x in s) for s in scopes] for t in vectors]
    tables = []
    for scope in scopes:
        options = list(product(range(2), repeat=len(scope)))
        tables.append(
            [
                {row for j, row in enumerate(options) if m >> j & 1}
                for m in range(1 << len(options))
            ]
        )
    states = list(product(*(range(len(t)) for t in tables)))
    graph = {}
    count = {}
    terms = {}
    moves = 0
    for state in states:
        db = [t[a] for t, a in zip(tables, state)]
        count[state] = sum(all(x in rel for x, rel in zip(a, db)) for a in projections)
        terms[state] = list(closure.terms(scopes, db, private))
        graph[state] = []
        for i in private:
            for a in range(len(tables[i])):
                b = state[i]
                if max((a & ~b).bit_count(), (b & ~a).bit_count()) != 1:
                    continue
                dest = state[:i] + (a,) + state[i + 1 :]
                graph[state].append((i, dest))
                moves += 1
    L = {}
    for s in states:
        L[s] = max(abs(count[s] - count[d]) for i, d in graph[s])
        assert L[s] == max(B[frozenset()] for p, E, B, M in terms[s])
        for i, d in graph[s]:
            for (p, E, B, M), (p2, E2, B2, M2) in zip(terms[s], terms[d]):
                assert (p, E) == (p2, E2)
                for a, b in ((B, B2), (M, M2)):
                    for J, val in b.items():
                        # Coefficients of the inequality after s_i -> s_i+1.
                        assert val <= a[J] + (a.get(J | {i}, 0) if i in E and i not in J else 0)
    diam = sum(2 ** len(scopes[i]) for i in private)
    for u, v in [(1, 3), (1, 2), (2, 3)]:
        h = (v - 1) // (v - u)
        scale = max(diam, h * (len(private) - 1))
        weights = [u**k * v ** (scale - k) for k in range(scale + 1)]
        opt = L
        for _ in range(scale):
            opt = {s: max(v * opt[s], u * max(opt[d] for _, d in graph[s])) for s in states}
        bounds = {}
        for s in states:
            best = [0, 0]
            for p, E, B, M in terms[s]:
                for vals in product(range(h + 1), repeat=len(E)):
                    z = dict(zip(E, vals))
                    for j, a in enumerate((B, M)):
                        score = weights[sum(vals)] * sum(
                            c * prod(z[i] for i in J) for J, c in a.items()
                        )
                        best[j] = max(best[j], score)
            assert min(best) >= opt[s]
            bounds[s] = best + [min(best)]
        for s in states:
            for i, d in graph[s]:
                assert all(v * a >= u * b for a, b in zip(bounds[s], bounds[d]))
    print(scopes, "private", sorted(private), len(states), "states", moves, "directed edits")
    return len(states), moves


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    total = [
        run(*pair)
        for pair in [
            (("x", "x", "xy"), {0, 1, 2}),
            (("x", "y", "xy"), {0, 1}),
            (("x", "y", "xy", "x"), {0, 1, 2}),
            (("x", "y", "z", "xy"), {0, 1, 2, 3}),
            (("xy", "yz", "zx"), {0, 1, 2}),
        ]
    ]
    print("Combined states and directed edits", list(map(sum, zip(*total))))
