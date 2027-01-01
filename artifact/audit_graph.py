"""Compare exact discounting on the full edit graph with the paper's decompositions.
Two values per column including the customer name. Run with assertions and NumPy.
All fractions have a common integer denominator v**16. No floating point.
"""

from itertools import product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "keys"))
from terminal import per_part

M = list(range(16))


def rows(m):
    return {(i // 2, i % 2) for i in range(4) if m >> i & 1}


K = [m for m in M if len({b for a, b in rows(m)}) == m.bit_count()]
full = [M] * 4
legal = [K, K, M, M]
idx = np.ix_(*legal)


def one_edit(a, b, replace):
    # With the target already present, a replacement gives a deletion.
    c = (a & ~b).bit_count()
    d = (b & ~a).bit_count()
    return (max(c, d) if replace else c + d) == 1


def neighbor(A, j, domain, replace=True, op=np.maximum):
    arr = A.swapaxes(0, j)
    out = np.empty_like(arr)
    for i, a in enumerate(domain):
        moves = [k for k, b in enumerate(domain) if one_edit(a, b, replace)]
        out[i] = op.reduce(arr[moves], axis=0)
    return out.swapaxes(0, j)


def local(count, domains, replace):
    return np.stack(
        [
            np.maximum(
                neighbor(count, j, domain, replace) - count,
                count - neighbor(count, j, domain, replace, np.minimum),
            )
            for j, domain in enumerate(domains)
        ],
        axis=-1,
    )


def discount(L, domains, u, v):
    # Sixteen moves suffice by deleting differences then inserting missing rows.
    a = L
    for step in range(16):
        nxt = v * a
        for j, domain in enumerate(domains):
            np.maximum(nxt, u * neighbor(a, j, domain), out=nxt)
        a = nxt
    return a


def insert_only(L, u, v, axes):
    a = L * v**16
    for j in axes:
        b = a.swapaxes(j, 0)
        for bit in (1, 2, 4, 8):
            for m in M:
                if m & bit:
                    continue
                np.maximum(b[m], u * (b[m | bit] // v), out=b[m])
    return a


def run():
    count = np.zeros((16,) * 4, dtype=np.int64)
    masks = np.ix_(*full)
    for values in product(range(2), repeat=5):
        path = np.ones_like(count)
        for j in range(4):
            path *= (masks[j] >> (2 * values[j] + values[j + 1])) & 1
        count += path
    U = local(count, full, True)
    assert np.array_equal(U, local(count, full, False))
    L = local(count[idx], legal, True)
    # S pivot pays for one matching F,R pair. T pivot optimized by order.
    join = np.zeros((9, 9, 1, 1), dtype=np.int64)
    best = np.zeros((9, 9, 16, 13), dtype=np.int64)
    for i, f in enumerate(K):
        for j, r in enumerate(K):
            join[i, j] = min(
                int(x not in {xx for a, xx in rows(f)}) + int(x not in {xx for xx, y in rows(r)})
                for x in range(2)
            )
            for s in M:
                best[i, j, s] = np.maximum.reduce(
                    [
                        per_part(rows(f), rows(r), rows(s), z, 12, (range(2), range(2)))
                        for z in range(2)
                    ]
                )
    right = np.zeros((16, 16), dtype=np.int64)
    for s, t in product(M, repeat=2):
        right[s, t] = max(
            sum(1 for yy, z in rows(s) for zz, b in rows(t) if y == yy and z == zz)
            for y in range(2)
        )
    deg = np.array(
        [max(sum(zz == z for zz, b in rows(t)) for z in range(2)) for t in M], dtype=np.int64
    )
    for u, v in [(1, 3), (1, 2), (2, 3), (3, 4), (5, 6)]:
        assert 32 * v**16 < 2**63
        weights = np.array([u**j * v ** (16 - j) for j in range(17)], dtype=np.int64)
        ins = insert_only(U, u, v, range(4))
        assert np.array_equal(ins, discount(U, full, u, v))
        exact = discount(L, legal, u, v)
        assert np.array_equal(exact[..., 0], ins[idx][..., 0])
        rscore = insert_only(right, u, v, range(2))
        rscore = np.where(np.array(K)[:, None, None, None] == 0, (rscore // v) * u, rscore)
        assert np.all(exact[..., 1] == rscore)
        sscore = np.maximum.reduce([np.minimum(2, deg + t) * weights[join + t] for t in range(3)])
        assert np.all(exact[..., 2] == sscore)
        tscore = (best * weights[:13]).max(axis=-1, keepdims=True)
        assert np.all(exact[..., 3] == tscore)
        print(
            "q =",
            str(u) + "/" + str(v),
            "verified",
            ins.size // 4,
            "unrestricted and",
            exact.size // 4,
            "two-key states, four pivots each",
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    run()
