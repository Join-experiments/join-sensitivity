"""A smooth statistic on four independent all-fresh set relations.
Usage: smooth(db, Fraction(9,10)) returns min(U,B), U and B. No DP release.
"""

from fractions import Fraction as F
from itertools import product
from envelope import prepare
from random import Random
import json, argparse
from pathlib import Path


def smooth(db, q):
    if not isinstance(q, F) or not 0 < q < 1:
        raise ValueError("Supply q as a Fraction strictly between zero and one")
    h = (q.denominator - 1) // (q.denominator - q.numerator)
    num, den = q.numerator, q.denominator
    factor = [num**j * den ** (3 * h - j) for j in range(3 * h + 1)]

    def best(v, c, k):
        j = max(0, min(h, -((v * den - (v + c) * num) // (c * (den - num))))) if c else 0
        return (v + c * j) * factor[k + j]

    U = B = 0
    for direction in (db, [{(b, a) for a, b in tab} for tab in reversed(db)]):
        A, D, W, H, C, R, S, inner, outer, _ = prepare(direction, h)
        for l in range(h + 1):
            U = max(U, *(best(v, c, l) for c, v in outer[l].items()))
        for s, t in product(range(h + 1), repeat=2):
            U = max(U, best((A + s) * inner[t], (A + s) * int(S or t > 0), s + t))
            B = max(
                B,
                best((A + s) * (W + t * D), (A + s) * (S + t), s + t),
                best(H + s * W + t * D * R + s * t * D, C + s * S + t * R + s * t, s + t),
            )
    return tuple(F(v, factor[0]) for v in (min(U, B), U, B))


def check():
    from path4 import solve

    rng = Random(2417)
    # Every subdatabase of two typed candidate rows per table. Each table also
    # admits one-step replacements. The statistic allows arbitrary fresh values.
    pairs = [[(0, 0), (1, 0)], [(0, 0), (0, 1)], [(0, 1), (1, 1)], [(0, 0), (1, 0)]]

    def materialize(code):
        return [
            {pair for j, pair in enumerate(tab) if code & (1 << (2 * i + j))}
            for i, tab in enumerate(pairs)
        ]

    counters = dict(instances=0, neighbors=0, replacements=0, loose=0, random_edges=0)
    peak = F(1)
    example = None

    def verify(db, q):
        nonlocal peak, example
        stats = smooth(db, q)
        val, U, B = stats
        answer = solve(db, q, prune=False)
        S = answer["exact"]
        assert B == answer["residual"] and 0 < S <= val <= U <= (1 + 1 / q) * S
        assert val <= 2 * S and U <= max(2, 1 / q) * S
        if q <= F(1, 2):
            assert B <= (1 + q) ** 3 * S
        counters["instances"] += 1
        counters["loose"] += int(val > S)
        if val / S > peak:
            peak = val / S
            example = dict(
                db=[sorted(tab) for tab in db],
                q=str(q),
                exact=str(S),
                statistic=str(val),
                upper=str(U),
                residual=str(B),
            )
        return stats

    def neighbors(a, b, q):
        assert all(x >= q * y and y >= q * x for x, y in zip(a, b))
        counters["neighbors"] += 1

    for q in (F(1, 5), F(1, 2), F(51, 100), F(2, 3), F(3, 4), F(4, 5)):
        scores = [verify(materialize(code), q) for code in range(256)]
        for code, a in enumerate(scores):
            for bit in range(8):
                if not code & (1 << bit):
                    neighbors(a, scores[code | (1 << bit)], q)
            for i in range(4):
                if (code >> (2 * i)) & 3 == 1:
                    neighbors(a, scores[code ^ (3 << (2 * i))], q)
                    counters["replacements"] += 1
    for _ in range(128):
        q = F(rng.randint(1, 16), 19)
        db = [
            {(i, j) for i, j in product(range(4), repeat=2) if rng.randrange(4) == 0}
            for t in range(4)
        ]
        a = verify(db, q)
        for k, tab in enumerate(db):
            fresh = (rng.randrange(4), 4)
            for remove in (False, True):
                if remove and not tab:
                    continue
                newtab = tab | {fresh}
                if remove:
                    newtab.remove(rng.choice(sorted(tab)))
                    counters["replacements"] += 1
                neighbors(a, smooth(db[:k] + [newtab] + db[k + 1 :], q), q)
                counters["random_edges"] += 1
    return dict(**counters, peak=str(peak), example=example)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    out = p.parse_args().out
    data = check()
    if out:
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="ascii")
    print(data)
