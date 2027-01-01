"""Typed cycles on independent sets. The expensive pass is shared by both bounds."""

import argparse, json, random, os, gc
from pathlib import Path
from statistics import median
from time import perf_counter_ns

for envname in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[envname] = "1"
import numpy as np
from scipy.sparse import csr_matrix
from workloads import inputs, archive


def normalize(tables):
    # Dictionaries are per variable, not global across columns.
    v = [{} for _ in tables]
    for j, tab in enumerate(tables):
        for a, b in tab:
            v[j][a] = None
            v[(j + 1) % len(v)][b] = None
    axes = [{a: i for i, a in enumerate(sorted(s))} for s in v] + [None]
    axes[-1] = axes[0]
    out = []
    for i, tab in enumerate(tables):
        r, c = axes[i : i + 2]
        ii, jj = zip(*[(r[a], c[b]) for a, b in tab])
        m = csr_matrix((np.ones(len(ii), dtype=np.int64), (ii, jj)), shape=(len(r), len(c)))
        assert m.nnz == len(tab) and m.data.max() == 1
        out.append(m)
    return out


def networks(folder, length):
    for name in ("Email", "GrQc", "Facebook", "Gnutella", "HepTh"):
        it = inputs(name, archive(name, folder, offline=True))
        kind, db = next(it)
        assert kind == "copies"
        edges = db[0]
        yield name, "copies", normalize([edges] * length)
        rng = random.Random(64741)
        sets = [set() for _ in range(length)]
        for row in sorted(edges):
            sets[rng.randrange(length)].add(row)
        yield name, "split", normalize(sets)


def orders(sf, length, ext):
    import duckdb

    db = duckdb.connect(
        ":memory:",
        config={
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
            "threads": "4",
        },
    )
    db.load_extension(ext.resolve().as_posix() if ext else "tpch")
    db.execute(f"call dbgen(sf={sf})")
    common = ["l_orderkey,l_partkey from lineitem", "ps_partkey,ps_suppkey from partsupp"]
    sql = (
        common + ["l_suppkey,l_orderkey from lineitem"]
        if length == 3
        else ["o_custkey,o_orderkey from orders"]
        + common
        + ["s_suppkey,c_custkey from supplier join customer on s_nationkey=c_nationkey"]
    )
    tabs = [set(db.execute("select distinct " + s).fetchall()) for s in sql]
    db.close()
    return normalize(tabs)


def workloads(folder, ext):
    for length in (3, 4):
        yield from networks(folder, length)
        for sf in (0.01, 0.1):
            yield "Orders", "sf" + str(sf), orders(sf, length, ext)


def peak(x):
    return int(x.data.max(initial=0))


def compute(mats, frontier=False):
    m = len(mats)
    assert m in (3, 4) and all(M.nnz > 0 and M.dtype == np.int64 for M in mats)
    # Each intermediate and full count bounded by full variable-domain product.
    # For large sparse dimensions use a tighter bound by two alternating edges.
    n = max(M.nnz for M in mats)
    assert n * n < 2**62
    hs = []
    two = []
    total = 0
    best = {}
    for i in range(m):
        A, B, C = (mats[(i + j) % m] for j in range(3))
        if frontier and m == 3:
            left = np.diff(A.indptr).astype(np.int64)
            right = np.bincount(B.indices, minlength=B.shape[1])
            best[0] = max(best.get(0, 0), int(left.max() + right.max()))
            buf = np.zeros(min(A.shape[1], n) + 1, dtype=np.int64)
        h = d = 0
        for start in range(0, A.shape[0], 256):
            end = min(A.shape[0], start + 256)
            ab = A[start:end] @ B
            d = max(d, peak(ab))
            if frontier and m == 3 and ab.nnz:
                values = np.repeat(left[start:end], np.diff(ab.indptr)) + right[ab.indices]
                np.maximum.at(buf, ab.data, values)
            abc = ab if m == 3 else ab @ C
            h = max(h, peak(abc))
            if i == 0:
                total += int(abc.multiply(mats[-1][:, start:end].T).sum())
        if frontier and m == 3:
            for k in np.flatnonzero(buf):
                best[int(k)] = max(best.get(int(k), 0), int(buf[k]))
        two.append(d)
        hs.append(h)
    if m == 3:
        coeff = [[h] for h in hs]
    else:
        # Residual R,S,T. C=max(ST), D=max(RS). All inputs nonempty.
        coeff = [[h, two[(i + 1) % m], two[i]] for i, h in enumerate(hs)]
    return dict(count=total, coeff=coeff, pairs=sorted(best.items()))


def bench(mats, reps):
    basic = compute(mats)
    istri = len(mats) == 3
    extra = compute(mats, True) if istri else basic
    assert basic["coeff"] == extra["coeff"] and basic["count"] == extra["count"]
    stamp = {"common": [], "triangle": []}
    for j in range(reps):
        for mode in ([False, True] if j % 2 == 0 else [True, False]) if istri else [False]:
            start = perf_counter_ns()
            result = compute(mats, mode)
            stamp["triangle" if mode else "common"].append(perf_counter_ns() - start)
            assert result == (extra if mode else basic)
    return dict(**extra, times_ns=stamp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extension", type=Path)
    p.add_argument("--reps", type=int, default=5)
    args = p.parse_args()
    records = []
    for name, kind, mats in workloads(args.data, args.extension):
        gc.collect()
        r = bench(mats, args.reps)
        r.update(dataset=name, variant=kind, length=len(mats), sizes=[M.nnz for M in mats])
        print(
            name,
            kind,
            len(mats),
            r["count"],
            round(median(r["times_ns"]["common"]) / 1e6, 2),
            flush=True,
        )
        records.append(r)
        args.out.write_text(json.dumps(records, indent=1) + "\n", encoding="utf8")
    assert len(records) == 24
