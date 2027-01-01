"""Single-run SQL profiling. Read the database created by generate.py."""

from pathlib import Path
import json, time, sys, argparse
import duckdb, psutil


def run(db, out):
    start = time.perf_counter()
    proc = psutil.Process()
    c = duckdb.connect(
        str(db),
        read_only=True,
        config={"memory_limit": "1350MB", "threads": "2", "preserve_insertion_order": "false"},
    )
    events = []

    def sql(q):
        now = time.perf_counter()
        v = c.execute(q).fetchone()
        elapsed = time.perf_counter() - now
        events.append([q, elapsed])
        print(round(elapsed, 3), q[:55], v, flush=True)
        return v

    sf, chunks = sql("select * from settings")
    assert sql("select count(*)=count(distinct x) from customers")[0]
    assert sql("select count(*)=count(distinct y) from r")[0]
    assert sql("select count(*) from s anti join r using(y)")[0] == 0
    # Check the projected pairs and slots really are sets across all chunks.
    for table, fields in [("s", "y,z"), ("suppliers", "z,b")]:
        assert not sql(
            f"select count(*) from (select {fields} from {table} group by {fields} having count(*)>1)"
        )[0]
    C = sql("select max(n) from (select x,z,count(*) n from r join s using(y) group by x,z)")[0]
    E = sql("select max(n) from (select z,count(*) n from s group by z)")[0]
    nr, ns = [sql("select count(*) from " + tb)[0] for tb in ["r", "s"]]
    maxr = sql("select max(n) from (select x,count(*) n from r group by x)")[0]
    maxs = sql("select max(n) from (select y,count(*) n from s group by y)")[0]
    rows = []
    for filtered in [False, True]:
        tag = "Orders" if filtered else "TPC-H"
        test = " where keep" if filtered else ""
        sql("create or replace temp table f as select x from customers" + test)
        sql(
            "create or replace temp table dt as select z,count(*) d from suppliers"
            + test
            + " group by z"
        )
        nf = sql("select count(*) from f")[0]
        nt, D = sql("select sum(d),max(d) from dt")
        nD = sql(f"select count(*) from dt where d={D}")[0]
        sql(
            "create or replace temp table weights as select y,sum(d)::bigint w from s join dt using(z) group by y"
        )
        W = sql("select max(w) from weights")[0]
        nW = sql(f"select count(*) from weights where w={W}")[0]
        x, X = sql(
            "select x,sum(w) v from weights join r using(y) group by x order by v desc,x limit 1"
        )
        n = sql("select sum(w) from f join r using(x) join weights using(y)")[0]
        nWrev = sql("select count(*) from f join r using(x)")[0]
        Xrev = sql(
            "select max(n) from (select z,count(*) n from f join r using(x) join s using(y) group by z)"
        )[0]
        assert nW >= 101 + maxr and nD >= 101 + maxs and nf >= 102 and nWrev >= 101 + E
        assert X >= max(D, E, 1) and Xrev > 0 and C >= 1 and W >= D
        sizes = [nf, nr, ns, nt]
        metrics = [
            dict(
                A=1, D=D, W=W, X=X, C=C, nD=nD, nW=nW, maxR=maxr, maxS=maxs, total=n, sizes=sizes
            ),
            dict(
                A=D,
                D=1,
                W=1,
                X=Xrev,
                C=C,
                nD=nf,
                nW=nWrev,
                maxR=E,
                maxS=1,
                total=n,
                sizes=sizes[::-1],
            ),
        ]
        rows.append(
            dict(
                dataset=tag,
                variant="SF" + f"{sf:g}",
                count=n,
                sizes=sizes,
                metrics=metrics,
                keys=dict(
                    dataset=tag,
                    variant="SF" + f"{sf:g}",
                    count=n,
                    X=X,
                    W=W,
                    D=D,
                    C=C,
                    E=E,
                    x=x,
                    available=nW - maxr,
                    unique_customer=True,
                    unique_order=True,
                    covered=True,
                ),
            )
        )
    elapsed = time.perf_counter() - start
    peak = proc.memory_info().peak_wset if sys.platform == "win32" else None
    rec = dict(
        duckdb=duckdb.__version__,
        threads=2,
        limit="1350MB",
        chunks=chunks,
        seconds=elapsed,
        peak_working_set_bytes=peak,
        rows=rows,
        events=events,
    )
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf8")
    print(elapsed, peak)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Use assertions")
    run(a.db, a.out)
