"""Linear-time profile merge for the exact fresh-path fallback, Section 7.4.
Set solve(..., monotone=True) in path4. Standard library. Comparisons use
the leftmost maximum, including on submatrices that have invalid entries.
"""


def row_maxima(rows, cols, entry, answer):
    if not rows:
        return
    # SMAWK column reduction. Strict comparisons retain the earlier tie.
    active = []
    for col in cols:
        while active:
            row = rows[len(active) - 1]
            if entry(row, col) <= entry(row, active[-1]):
                break
            active.pop()
        if len(active) < len(rows):
            active.append(col)
    row_maxima(rows[1::2], active, entry, answer)
    pos = {j: k for k, j in enumerate(active)}
    left = 0
    for i in range(0, len(rows), 2):
        right = pos[answer[rows[i + 1]]] if i + 1 < len(rows) else len(active) - 1
        r = rows[i]
        answer[r] = max(active[left : right + 1], key=lambda j: entry(r, j))
        left = right


def merge(dp, price, base, prefix, charge=None):
    """Maximize over a prior budget and t link additions with optional activation.
    dp is nonnegative and indexed by at-most budget. prefix[0]=0 and
    its successive increments are nonnegative and nonincreasing.
    """
    n = len(dp) - price

    def entry(r, j):
        if charge is not None:
            charge()
        if j > r:
            return -1
        return dp[j] + base + prefix[min(r - j, len(prefix) - 1)]

    opt = [None] * n
    row_maxima(range(n), range(n), entry, opt)
    result = dp.copy()
    for r, j in enumerate(opt):
        value = entry(r, j)
        result[r + price] = max(dp[r + price], value) if price else value
    return result


if __name__ == "__main__":
    from fractions import Fraction as Q
    from itertools import accumulate, product, combinations_with_replacement
    from random import Random
    from path4 import solve
    from envelope import solve_grid

    def compare(old, price, init, inc):
        pref = list(accumulate(inc, initial=0))
        expected = old.copy() if price else [0] * len(old)
        for l in range(price, len(old)):
            expected[l] = max(
                expected[l],
                max(old[l - j - price] + w + init for j, w in enumerate(pref) if j + price <= l),
            )
        assert merge(old, price, init, pref) == expected

    count = 0
    for n in range(1, 8):
        for prior in combinations_with_replacement(range(4), n):
            for inc in combinations_with_replacement(range(4), n - 1):
                for price in (0, 1):
                    compare(list(prior), price, n % 3, inc[::-1])
                    count += 1
    print("Exhaustive small profile merges", count)
    rng = Random(73218)
    for _ in range(500):
        n = rng.randint(2, 145)
        compare(
            sorted(rng.choices(range(1400), k=n)),
            rng.randrange(2),
            rng.randrange(100),
            sorted(rng.choices(range(45), k=rng.randrange(n)), reverse=True),
        )
    print("Random profile merges", 500)
    for j in range(64):
        db = [
            {(a, b) for a, b in product(range(3), repeat=2) if rng.randrange(4) == 0}
            for _ in range(4)
        ]
        q = Q(rng.randrange(1, 7), 7)
        a = solve(db, q, prune=False)
        b = solve(db, q, prune=False, monotone=True)
        assert a["exact"] == b["exact"]
    print("Unpruned paired solver checks", 64)
    for k in (2, 4, 6, 8, 9, 10):
        db = [
            {(1, 1)},
            {(1, i) for i in range(1, k + 1)},
            {(i, 1) for i in range(1, 9)},
            {(1, j) for j in range(1, 21)},
        ]
        _, _, lo, hi, _ = solve_grid(db, (10,))[0]
        vals = [
            solve(db, Q(9, 10), prune=prune, monotone=fast)["exact"]
            for prune, fast in product([False, True], repeat=2)
        ]
        assert len(set(vals)) == 1 and lo <= vals[0] <= hi and lo < hi
        if k >= 8:
            assert (lo, hi, vals[0]) == (160, 162, 160 if k == 8 else 162)
        print("Orders", k, "interval", lo, hi, "exact", vals[0])
    for h in [16, 64, 256, 1024]:
        cells = []
        merge(
            [i * i // 5 for i in range(2 * h + 1)],
            1,
            2,
            list(accumulate(range(2 * h, 0, -1), initial=0)),
            lambda: cells.append(1),
        )
        print("h", h, "matrix probes", len(cells), "quadratic candidates", h * (2 * h + 1))
