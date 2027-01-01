"""Unoptimized oracles to attack the closure and specialized formulas."""

from itertools import product, combinations, permutations
from random import Random
from fractions import Fraction as F
from pathlib import Path
import argparse, json
from closure import family, solve, exponents
from cycle_scores import weights, pareto, closure, scalar, vector, analytic, tri_exact
from cycle_counts import compute, normalize
from degree_shortcut import stats, evaluate


def cycle(length):
    return [(i, (i + 1) % length) for i in range(length)]


def orders(scopes, private, p):
    def U(indices):
        return set().union(*(scopes[i] for i in indices))

    found = {}
    E = set(private) - {p}
    for k in range(len(E) + 1):
        for seq in permutations(E, k):
            chain = [U((p,) + seq[:i]) for i in range(k + 1)]
            if all(a < b for a, b in zip(chain, chain[1:])):
                found[frozenset(seq)] = frozenset(
                    i for i in private if set(scopes[i]) <= chain[-1]
                )
    return found


def manual_triangle(tables, n):
    h = n - 1
    # Direct choices of missing neighbors per arm. There are h new possible
    # common values beyond the two observed labels. x=2 or y=2 is a new pivot key.
    best = F(0)
    q = F(h, n)
    for i in range(3):
        x, y = tables[i], tables[(i + 1) % 3]
        for a, b in product(range(3), repeat=2):
            A = {z for r, z in x if r == a}
            B = {z for z, r in y if r == b}

            def versions(Z):
                return [
                    (j, Z | set(news))
                    for j in range(h + 1)
                    for news in combinations(set(range(2 + h)) - Z, j)
                ]

            for (j, L), (k, R) in product(versions(A), versions(B)):
                best = max(best, len(L & R) * q ** (j + k))
    return best


def manual_square(db, n):
    # Enumerate the two terminal sets, then every missing middle row has
    # exactly unit gain on their product. h new values per terminal suffice.
    h = n - 1
    q = F(h, n)
    best = F(0)
    for i in range(4):
        R, S, T = [db[(i + j) % 4] for j in range(3)]
        for a, b in product(range(3), repeat=2):
            A = {z for r, z in R if r == a}
            B = {z for z, r in T if r == b}

            def versions(Z):
                return [
                    (j, Z | set(news))
                    for j in range(h + 1)
                    for news in combinations(set(range(2 + h)) - Z, j)
                ]

            for (j, L), (k, D) in product(versions(A), versions(B)):
                v = sum((y, z) in S for y in L for z in D)
                for t in range(min(h, len(L) * len(D) - v) + 1):
                    best = max(best, (v + t) * q ** (j + k + t))
    return best


def run():
    rng = Random(417305)
    total = direct = upper = cases = fastpairs = 0
    for m in (3, 4):
        for _ in range(32):
            db = [
                set(rng.sample(list(product(range(2), repeat=2)), rng.randint(1, 4)))
                for _ in range(m)
            ]
            c = compute(normalize(db), m == 3)
            actual = sum(
                all((a[i], a[(i + 1) % m]) in db[i] for i in range(m))
                for a in product(range(2), repeat=m)
            )
            assert c["count"] == actual
            rows = pareto(c["coeff"])
            a = stats(normalize(db))
            for change in (False, True):
                other = [r.copy() for r in db]
                pos = rng.randrange(m)
                if change:
                    other[pos].remove(sorted(other[pos])[0])
                other[pos].add((rng.randrange(2), 2))
                b = stats(normalize(other))
                for n in (2, 3, 7, 40):
                    x = evaluate(a, n)
                    y = evaluate(b, n)
                    assert n * x >= (n - 1) * y and n * y >= (n - 1) * x
                    fastpairs += 1
            for n in (2, 3, 4, 7):
                v = solve(cycle(m), db, range(m), F(n - 1, n))
                B = scalar(rows, n)
                C = closure(rows, n)
                den = weights(n)[0]
                assert (
                    B == analytic(rows, n) == vector(rows, n)
                    and v["residual"] == F(B, den)
                    and v["closure"] == F(C, den)
                )
                total += 1
                if n <= 3:
                    if m == 3:
                        S = manual_triangle(db, n)
                        assert S == F(tri_exact(c["pairs"], n), den)
                    else:
                        S = manual_square(db, n)
                    assert S <= v["minimum"] and S <= F(evaluate(a, n), den)
                    direct += 1
    # Both optimizer implementations see all possible sorted and unsorted
    # linear coefficients, including zero codegrees. Independent triple search.
    for n in (2, 3, 5, 11):
        for H, a, b in product((0, 1, 10, 1000), range(6), range(6)):
            r = pareto([(H, a, b)])
            vals = [0, 0]
            for i, j, k in product(range(n), repeat=3):
                u = H + a * i + j + b * k + i * j + i * k + j * k
                w = weights(n)[i + j + k]
                vals[0] = max(vals[0], u * w)
                vals[1] = max(vals[1], (u + i * j * k) * w)
            assert vals[0] == closure(r, n) and vals[1] == scalar(r, n) == vector(
                r, n
            ) == analytic(r, n)
            cases += 1
    for _ in range(200):
        m = rng.randint(2, 5)
        variables = list(range(rng.randint(1, 5)))
        scopes = [
            tuple(rng.sample(variables, rng.randint(1, min(3, len(variables))))) for _ in range(m)
        ]
        tabs = [
            set(rng.sample(list(product((0, 1), repeat=len(s))), rng.randrange(3))) for s in scopes
        ]
        private = rng.sample(range(m), rng.randint(1, m))
        for p in private:
            assert family(scopes, private, p) == orders(scopes, private, p)
        p = rng.choice(private)
        for n in (2, 3):
            q = F(n - 1, n)
            a = solve(scopes, tabs, private, q)
            for replace in (False, True):
                other = [set(t) for t in tabs]
                if replace and other[p]:
                    other[p].remove(min(other[p]))
                other[p].add(tuple(2 for _ in scopes[p]))
                b = solve(scopes, other, private, q)
                for k in ("residual", "closure", "minimum"):
                    assert (
                        a[k] >= a["local"]
                        and b[k] >= b["local"]
                        and a[k] >= q * b[k]
                        and b[k] >= q * a[k]
                    )
                upper += 1
    # Exhaust all total distances on each saved frontier.
    single = [{(0, 0)} for _ in range(3)]
    got = compute(normalize(single), True)
    assert F(tri_exact(got["pairs"], 6), 6**15) == F(625, 432) == manual_triangle(single, 6)
    grids = checks = 0

    def brute(pairs, n):
        h = n - 1
        return max(
            max(min(i + k, (d + k) // 2) for i, d in pairs) * (n - 1) ** k * n ** (3 * h - k)
            for k in range(2 * h + 1)
        )

    for rec in json.loads(Path(__file__).with_name("cycle_counts.json").read_text()):
        if rec["length"] == 3:
            for n in (10, 40, 80, 320):
                pairs = rec["pairs"]
                assert brute(pairs, n) == tri_exact(pairs, n)
                grids += 1
    assert grids == 48
    for n, i, gap in product(range(2, 25), range(12), range(36)):
        pairs = [(i, 2 * i + gap)]
        assert brute(pairs, n) == tri_exact(pairs, n)
        checks += 1
    assert exponents([(0, 1), (0,)], range(2), range(2)) == (0, 0)
    exps = {}
    for name, sc in [
        ("triangle", cycle(3)),
        ("square", cycle(4)),
        ("path", [(j, j + 1) for j in range(4)]),
        ("clique4", list(combinations(range(4), 2))),
        ("clique5", list(combinations(range(5), 2))),
    ]:
        exps[name] = list(map(str, exponents(sc, range(len(sc)), range(6))))
    assert (
        exps["triangle"] == ["1", "0"]
        and exps["square"] == ["2", "1"]
        and exps["path"] == ["1", "1"]
    )
    return dict(
        triangle_grids=grids,
        triangle_breakpoints=checks,
        degree_neighbors=fastpairs,
        specialized_vs_generic=total,
        direct_optima=direct,
        arithmetic_cases=cases,
        neighbors=upper,
        exponents=exps,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = run()
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result)
