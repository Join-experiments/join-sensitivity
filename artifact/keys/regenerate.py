"""Recompute the six projection summaries and test legal row replacements.

Requires DuckDB 2.0.1 and its signed tpch extension. No network access.
Use --out to explicitly choose a destination for the new summary.
"""

import argparse
import json
from pathlib import Path
import duckdb


def measure(db, filtered, sf):
    def scalar(statement):
        return db.execute(statement).fetchone()[0]

    f_filter = "where c_mktsegment='BUILDING'" if filtered else ""
    t_filter = "where ps_availqty>=500" if filtered else ""
    db.execute(
        f"create or replace temp table f as select distinct c_name a, c_custkey x from customer {f_filter}"
    )
    db.execute(
        f"create or replace temp table t as select distinct ps_partkey z, ps_suppkey b from partsupp {t_filter}"
    )
    assert scalar("select count(*)=count(distinct x) from f")
    # Only the base instance needs to have all y keys of S in R.
    # Changes to the four materialized tables need not preserve this inclusion.
    assert scalar("select count(*)=count(distinct y) from r")
    assert scalar("select count(*) from s anti join r using(y)") == 0
    db.execute("create or replace temp table deg as select z,count(*) d from t group by z")
    db.execute("""create or replace temp table weighted as
                  select y, sum(d)::bigint w from s join deg using(z) group by y""")
    db.execute("""create or replace temp table hx as
                  select x,sum(w)::bigint val from r join weighted using(y) group by x""")
    x, X = db.execute("select x,val from hx order by val desc,x limit 1").fetchone()
    W = scalar("select max(w) from weighted")
    D = scalar("select max(d) from deg")
    E = scalar("select max(n) from (select z,count(*) n from s group by z)")
    C = scalar("""select max(n) from
                  (select x,z,count(*) n from r join s using(y) group by x,z)""")
    N = scalar("select count(*) from f join r using(x) join s using(y) join t using(z)")
    assert N == scalar("select sum(val) from hx join f using(x)")
    # Reassign a prefix of distinct orders, each currently owned by another key.
    db.execute(f"""create or replace temp table moves as
                  select y,row_number() over(order by y) j
                  from r join weighted using(y) where x<>{x} and w={W}""")
    n_moves = scalar("select count(*) from moves")
    assert n_moves >= 101
    for k in [0, 17, 18, 20, 21, 22, 23, 101]:
        # The support of the proposed F pivot after k edits. Only x is needed.
        # The remaining orders keep their owners and every order stays unique.
        after = scalar(f"""with owned as (
            select y from r where x={x}
            union all select y from moves where j<={k})
            select count(*) from owned join s using(y) join t using(z)""")
        assert after == X + k * W
    return dict(
        dataset="Orders" if filtered else "TPC-H",
        variant="SF" + str(sf),
        count=N,
        X=X,
        W=W,
        D=D,
        E=E,
        C=C,
        x=x,
        available=n_moves,
        unique_customer=True,
        unique_order=True,
        covered=True,
    )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--extension", type=Path)
    args.add_argument("--out", required=True, type=Path)
    opts = args.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    print("DuckDB", duckdb.__version__)
    data = []
    for sf in [0.01, 0.1, 1]:
        db = duckdb.connect(
            ":memory:",
            config={
                "threads": "4",
                "autoinstall_known_extensions": "false",
                "autoload_known_extensions": "false",
            },
        )
        try:
            db.load_extension(opts.extension.resolve().as_posix() if opts.extension else "tpch")
            db.execute(f"call dbgen(sf={sf})")
            db.execute(
                "create temp table r as select distinct o_custkey x, o_orderkey y from orders"
            )
            db.execute(
                "create temp table s as select distinct l_orderkey y, l_partkey z from lineitem"
            )
            for filtered in [False, True]:
                row = measure(db, filtered, sf)
                data.append(row)
                print(row, flush=True)
        finally:
            db.close()
    opts.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
