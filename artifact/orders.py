"""Synthetic TPC-H projections. Requires DuckDB with the official signed tpch extension."""

from pathlib import Path
import json, argparse
import duckdb, numpy as np
from verify_sweep import bump

H = 101
z = np.arange(H + 1, dtype=np.int64)


def metrics(c, tables):
    # All relations are sets. Reverse orientation also swaps columns.
    for tag, tab in zip("frst", tables):
        c.execute(f"create or replace temp view v{tag} as select * from ({tab}) tmp(i,j)")
    v = {}

    def num(q):
        return int(c.execute(q).fetchone()[0])

    v["sizes"] = [num(f"select count(*) from v{k}") for k in "frst"]
    c.execute("create or replace temp table deg as select i,count(*) d from vt group by i")
    c.execute(
        "create or replace temp table wt as select vs.i,sum(d) w from vs join deg on vs.j=deg.i group by vs.i"
    )
    c.execute(
        "create or replace temp table base as select vr.i,sum(w) h from vr join wt on vr.j=wt.i group by vr.i"
    )
    for k, q in {
        "A": "select max(a) from (select count(*) a from vf group by j)",
        "D": "select max(d) from deg",
        "W": "select max(w) from wt",
        "X": "select max(h) from base",
        "C": "select max(k) from (select count(*) k from vr join vs on vr.j=vs.i group by vr.i,vs.j)",
        "nD": "select count(*) from deg where d=(select max(d) from deg)",
        "nW": "select count(*) from wt where w=(select max(w) from wt)",
        "maxR": "select max(k) from (select count(*) k from vr group by i)",
        "maxS": "select max(k) from (select count(*) k from vs group by i)",
        "total": "select sum(h) from vf join base on vf.j=base.i",
    }.items():
        v[k] = num(q)
    assert min(v[k] for k in ("A", "D", "W", "X", "C")) >= 1
    return v


def profiles(m):
    A, D, W, X, C = (m[k] for k in ("A", "D", "W", "X", "C"))
    # Enough maximizing keys missing at EVERY key, checked in each orientation.
    assert m["nD"] >= m["maxS"] + H and m["nW"] >= m["maxR"] + H
    assert (A + 3 * H + 1) * (X + W + D + C + (H + 1) ** 3) * (D + 1) < 2**62
    lo, hi, b = np.zeros((3, 3 * H + 1), dtype=np.int64)
    for l in range(2 * H + 1):
        s = z[max(l - H, 0) : min(H, l) + 1, None]
        t = l - s
        inside = ((A + s) * (W + t * D + z)).max(axis=0)
        bump(lo, l, inside)
        bump(hi, l, inside)
        bump(hi, l, X + l * max(W, D) + (C + l) * z)
        if l <= H:
            # Take a maximizing base key. Its positive count implies codegree >=1.
            bump(lo, l, X + l * W + z)
        bump(b, l, ((A + s) * (W + t * D + z + t * z)).max(axis=0))
        bump(b, l, (X + s * W + t * D + s * t * D + z * (C + s + t + s * t)).max(axis=0))
    return np.array([lo, hi, b])


def build(sf, ext, filtered):
    c = duckdb.connect(
        ":memory:",
        config={
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
            "threads": "4",
        },
    )
    try:
        c.load_extension(str(ext.resolve().as_posix()) if ext else "tpch")
        c.execute(f"call dbgen(sf={sf})")
        for k, sql in enumerate(
            (
                "c_name,c_custkey from customer",
                "o_custkey,o_orderkey from orders",
                "l_orderkey,l_partkey from lineitem",
                "ps_partkey,ps_suppkey from partsupp",
            )
        ):
            if filtered and k == 0:
                sql += " where c_mktsegment='BUILDING'"
            if filtered and k == 3:
                sql += " where ps_availqty>=500"
            c.execute(f"create temp table t{k}(i,j) as select distinct {sql}")
        fwd = metrics(c, [f"select i,j from t{i}" for i in range(4)])
        rev = metrics(c, [f"select j,i from t{i}" for i in reversed(range(4))])
        print(sf, fwd, rev, flush=True)
        n = c.execute(
            "select count(*) from t0 join t1 on t0.j=t1.i join t2 on t1.j=t2.i join t3 on t2.j=t3.i"
        ).fetchone()[0]
        assert n == fwd["total"] == rev["total"]
        lo, hi, b = np.maximum(profiles(fwd), profiles(rev))
        assert lo[0] == hi[0] == b[0] and np.all(lo <= hi)
        return dict(
            dataset="Orders" if filtered else "TPC-H",
            variant="SF" + str(sf),
            count=n,
            sizes=fwd["sizes"],
            cap=H,
            duckdb=duckdb.__version__,
            metrics=[fwd, rev],
            lower=lo.tolist(),
            upper=hi.tolist(),
            residual=b.tolist(),
        )
    finally:
        c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extension", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [
        build(sf, args.extension, filtered) for filtered in (False, True) for sf in (0.01, 0.1, 1)
    ]
    args.out.write_text(
        json.dumps(rows, indent=None, separators=(",", ":")) + "\n", encoding="utf8"
    )
