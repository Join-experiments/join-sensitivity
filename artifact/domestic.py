"""Cross-check the domestic supplier square via grouped SQL at the generated state.
Nation identities are used to compress initial evaluation, never to constrain future edits.
"""

import duckdb, json, argparse
from time import perf_counter_ns
from pathlib import Path
from statistics import median


def compute(db):
    def peak(sql):
        return db.execute("select max(n) from (select count(*) n from " + sql + ")").fetchone()[0]

    # All nations participate on each side and have orders.
    assert db.execute("select count(distinct cn) from f").fetchone()[0] == 25
    assert db.execute("select count(distinct sn) from s").fetchone()[0] == 25
    assert db.execute("select count(*) from customer where c_nationkey is null").fetchone()[0] == 0
    # F, R, S, T. TF ends on an order with a unique customer.
    d = [
        peak("f join r using (o) group by c,p"),
        peak("r join s using (p) group by o,l"),
        peak("s group by p,sn"),
        1,
    ]
    # ST and STF give the same peak since every relevant nation has orders.
    h = [
        peak("f join r using (o) join s using (p) group by c,l"),
        peak("r join s using (p) group by o,sn"),
        d[2],
        peak("f join r using (o) group by cn,p"),
    ]
    val = db.execute(
        "select count(*) from f join r using (o) join s using (p) where cn=sn"
    ).fetchone()[0]
    return dict(coeff=[[h[i], d[(i + 1) % 4], d[i]] for i in range(4)], count=val)


def run(sf, ext):
    c = duckdb.connect(
        ":memory:",
        config={
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
            "threads": "1",
        },
    )
    c.load_extension(ext.resolve().as_posix() if ext else "tpch")
    c.execute(f"call dbgen(sf={sf})")
    c.execute(
        "create temp table f as select o_custkey c,o_orderkey o,c_nationkey cn from orders join customer on o_custkey=c_custkey"
    )
    c.execute("create temp table r as select distinct l_orderkey o,l_partkey p from lineitem")
    c.execute(
        "create temp table s as select ps_partkey p,ps_suppkey l,s_nationkey sn from partsupp join supplier on ps_suppkey=s_suppkey"
    )
    sizes = [
        c.execute("select count(*) from " + q).fetchone()[0]
        for q in ["f", "r", "s", "supplier join customer on s_nationkey=c_nationkey"]
    ]
    result = compute(c)
    stamps = []
    for _ in range(5):
        start = perf_counter_ns()
        other = compute(c)
        stamps.append(perf_counter_ns() - start)
        assert result == other
    c.close()
    return dict(
        dataset="Orders",
        variant="sf" + str(sf),
        length=4,
        sizes=sizes,
        **result,
        pairs=[],
        times_ns=dict(common=stamps, triangle=[]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extension", type=Path)
    ap.add_argument("--compare", type=Path)
    a = ap.parse_args()
    data = [run(sf, a.extension) for sf in (0.01, 0.1)]
    a.out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf8")
    for row in data:
        print(row["variant"], row["count"], row["coeff"], median(row["times_ns"]["common"]) / 1e6)
    if a.compare:
        orig = json.loads(a.compare.read_text(encoding="utf8"))
        for row in data:
            other = next(
                x
                for x in orig
                if x["dataset"] == "Orders" and x["length"] == 4 and x["variant"] == row["variant"]
            )
            assert all(row[key] == other[key] for key in ["sizes", "coeff", "count"])
