"""Reference implementation of the closure polynomial, B, and their minimum.
For small joins. Scopes are tuples of distinct variable names. Domains do not
enter the two polynomials. Tables are sets of tuples; public tables never change.
"""

from fractions import Fraction
from itertools import combinations, product
from collections import Counter
from math import prod
from functools import lru_cache


def family(scopes, private, p):
    """Compute all reachable index sets. Each ordering contributes only once."""
    scope = list(map(frozenset, scopes))
    private = frozenset(private)
    seen = {}

    def visit(chosen, variables):
        if chosen in seen:
            return
        close = frozenset(i for i in private if scope[i] <= variables)
        seen[chosen] = close
        for i in sorted(private - close):
            visit(chosen | {i}, variables | scope[i])

    visit(frozenset(), scope[p])
    return seen


def terms(scopes, db, private):
    assert len(scopes) == len(db) and private
    assert all(s and len(set(s)) == len(s) for s in scopes)
    assert all(len(s) == len(row) for s, t in zip(scopes, db) for row in t)
    assert all(isinstance(t, (set, frozenset)) for t in db)
    private = frozenset(private)

    @lru_cache(None)
    def coefficient(erased):
        pinned = set().union(*(scopes[i] for i in erased))
        rows = [{}]
        for i, table in enumerate(db):
            if i in erased:
                continue
            nxt = []
            for row in table:
                new = dict(zip(scopes[i], row))
                for binding in rows:
                    if all(v not in binding or binding[v] == x for v, x in new.items()):
                        nxt.append(binding | new)
            rows = nxt
        groups = Counter(frozenset((v, x) for v, x in b.items() if v in pinned) for b in rows)
        return max(groups.values(), default=0)

    for p in sorted(private):
        E = sorted(private - {p})
        old = {
            frozenset(j): coefficient(frozenset(j) | {p})
            for r in range(len(E) + 1)
            for j in combinations(E, r)
        }
        new = {j: coefficient(c) for j, c in family(scopes, private, p).items()}
        yield p, E, old, new


def solve(scopes, db, private, q):
    if not isinstance(q, Fraction) or not 0 < q < 1:
        raise ValueError("Use a rational q strictly between zero and one")
    h = (q.denominator - 1) // (q.denominator - q.numerator)
    best = [Fraction(0), Fraction(0)]
    local = 0
    for p, E, old, new in terms(scopes, db, private):
        local = max(local, old[frozenset()])
        for nums in product(range(h + 1), repeat=len(E)):
            budget = dict(zip(E, nums))
            scale = q ** sum(nums)
            for idx, t in enumerate((old, new)):
                value = sum(c * prod(budget[i] for i in j) for j, c in t.items())
                best[idx] = max(best[idx], value * scale)
    return dict(local=local, residual=best[0], closure=best[1], minimum=min(best))


def exponents(scopes, private, fresh):
    """Exact primal/dual certificates reconstructed from LP solutions.
    Optional NumPy and SciPy. Fails explicitly on an uncertified reconstruction.
    """
    import numpy as np
    from scipy.optimize import linprog

    s = list(map(set, scopes))
    private = frozenset(private)

    @lru_cache(None)
    def rho(c):
        eligible = set().union(*(s[i] for i in c)) & set(fresh)
        for i in set(range(len(s))) - c:
            eligible -= s[i]
        result = Fraction(0)
        for p in c:
            vs = sorted(eligible - s[p])
            if not vs:
                continue
            M = np.array([[int(v in s[i]) for i in sorted(c - {p})] for v in vs], dtype=int)
            lp = linprog(
                np.ones(M.shape[1]),
                A_ub=-M,
                b_ub=-np.ones(len(vs)),
                bounds=(0, None),
                method="highs",
            )
            if not lp.success:
                raise ArithmeticError("cover solve failed")
            w = [Fraction(float(v)).limit_denominator(100000) for v in lp.x]
            dual = [Fraction(-float(v)).limit_denominator(100000) for v in lp.ineqlin.marginals]
            if not (
                min(w + dual) >= 0
                and sum(w) == sum(dual)
                and all(sum(w[j] for j, v in enumerate(row) if v) >= 1 for row in M)
                and all(sum(dual[j] for j, v in enumerate(col) if v) <= 1 for col in M.T)
            ):
                raise ArithmeticError("fractional cover reconstruction was not certified")
            result = max(result, sum(w))
        return result

    return (
        len(private) - 1 - rho(private),
        max(len(j) - rho(c) for p in private for j, c in family(scopes, private, p).items()),
    )
