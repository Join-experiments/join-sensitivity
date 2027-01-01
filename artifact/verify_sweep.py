"""Compute the path certificates and residual profile for all budgets."""

import numpy as np
from scipy.sparse import csr_matrix
from independent import profiles

H = 101
z = np.arange(H + 1, dtype=np.int64)


def bump(profile, offset, arr):
    sel = profile[offset : offset + len(arr)]
    np.maximum(sel, arr, out=sel)


def residual(db):
    coef = profiles(db)
    prof = np.zeros(3 * H + 1, dtype=np.int64)
    total = 0
    for p in (1, 2, 4, 8):
        a, b, c = [bit for bit in (1, 2, 4, 8) if bit != p]
        t0 = np.array(
            [
                coef[15 ^ p ^ (a if j & 1 else 0) ^ (b if j & 2 else 0) ^ (c if j & 4 else 0)]
                for j in range(8)
            ],
            dtype=np.int64,
        )
        if sum(int(v) * H ** i.bit_count() for i, v in enumerate(t0)) >= 2**62:
            raise OverflowError("profile exceeds arithmetic guard")
        for l in range(2 * H + 1):
            s = z[max(l - H, 0) : min(l, H) + 1, None]
            t = l - s
            # Enumerate every triple. Reduce the matrix over pairs with s+t=l.
            fixed = t0[0] + t0[1] * s + t0[2] * t + t0[3] * s * t
            slope = t0[4] + t0[5] * s + t0[6] * t + t0[7] * s * t
            bump(prof, l, np.max(fixed + slope * z, axis=0))
            total += len(s) * len(z)
    if total != 4 * (H + 1) ** 3:
        raise AssertionError(total)
    return prof


def axis(values):
    return {v: i for i, v in enumerate(set(values))}


def matrix(table, rows, cols):
    i, j = zip(*[(rows[x], cols[y]) for x, y in table])
    return csr_matrix(
        (np.ones(len(i), dtype=np.int64), (i, j)), shape=(len(rows) + 1, len(cols) + 1)
    )


def certificates(db):
    F, R, S, T = db
    xx = axis([x for a, x in F] + [x for x, y in R])
    yy = axis([y for x, y in R] + [y for y, b in S])
    zz = axis([b for y, b in S] + [b for b, a in T])
    a = np.bincount([xx[x] for _, x in F]).max()
    d = np.bincount([zz[b] for b, _ in T], minlength=len(zz) + 1)
    mat = matrix(R, xx, yy)
    mid = matrix(S, yy, zz)
    w = mid @ d
    old = mat @ w
    codeg = (mat @ mid).max(axis=1).toarray().reshape(-1)
    # Determine the best exact inner residual by recomputing the missing
    # degree vector for every y. The workloads all have S nonempty.
    tail = np.zeros(H + 1, dtype=np.int64)
    for i in range(mid.shape[0]):
        rem = d.copy()
        rem[mid.indices[mid.indptr[i] : mid.indptr[i + 1]]] = 0
        best_extra = np.sort(np.pad(rem, (0, H)))[::-1][:H]
        np.maximum(tail, w[i] + np.r_[0, best_extra.cumsum()], out=tail)
    inner = np.zeros(3 * H + 1, dtype=np.int64)
    # All combinations of s,t,u. Only the inner product is separable.
    for l in range(2 * H + 1):
        t = z[max(l - H, 0) : min(H, l) + 1]
        bump(inner, l, (a + z) * np.max(tail[t] + l - t))
    # Recompute end bounds by individual x and codegree using sorted arrays.
    dmax = int(d.max())
    by_c = {}
    for i, cv in enumerate(codeg):
        rem = w.copy()
        rem[mat.indices[mat.indptr[i] : mat.indptr[i + 1]]] = 0
        gain = np.sort(np.pad(rem, (0, 2 * H)))[::-1][: 2 * H]
        upper = old[i] + np.r_[0, np.maximum(gain, dmax).cumsum()]
        lower = old[i] + np.r_[0, gain[:H].cumsum()]
        if cv not in by_c:
            by_c[cv] = (upper, lower)
        else:
            u0, l0 = by_c[cv]
            np.maximum(u0, upper, out=u0)
            np.maximum(l0, lower, out=l0)
    up = np.zeros((2 * H + 1, H + 1), dtype=np.int64)
    low = np.zeros((H + 1, H + 1), dtype=np.int64)
    for c, (u0, l0) in by_c.items():
        np.maximum(up, u0[:, None] + (c + np.arange(2 * H + 1)[:, None]) * z, out=up)
        np.maximum(low, l0[:, None] + c * z, out=low)
    uprof, lprof = inner.copy(), inner.copy()
    for j, row in enumerate(up):
        bump(uprof, j, row)
    for j, row in enumerate(low):
        bump(lprof, j, row)
    return np.array([inner, lprof, uprof])
