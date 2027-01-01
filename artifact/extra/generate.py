"""Generate only the four projections needed for the scale experiment."""

import argparse, time
from pathlib import Path
import duckdb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("--sf", type=float, default=10)
    p.add_argument("--chunks", type=int, default=20)
    p.add_argument("--extension", type=Path)
    a = p.parse_args()
    if a.db.exists():
        raise ValueError("Choose a new path for the database")
    c = duckdb.connect(
        str(a.db),
        config={
            "memory_limit": "1250MB",
            "threads": 2,
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
            "preserve_insertion_order": "false",
        },
    )
    c.load_extension(a.extension.resolve().as_posix() if a.extension else "tpch")
    sql = {
        "customers": "select c_custkey x,c_mktsegment='BUILDING' keep from customer",
        "r": "select o_custkey x,o_orderkey y from orders",
        "s": "select distinct l_orderkey y,l_partkey z from lineitem",
        "suppliers": "select ps_partkey z,ps_suppkey b,ps_availqty>=500 keep from partsupp",
    }
    # x is unique, so the count projections never need the actual names.
    start = time.perf_counter()
    for i in range(a.chunks):
        c.execute(f"call dbgen(sf={a.sf},children={a.chunks},step={i})")
        for table, query in sql.items():
            prefix = f"create table {table} as " if not i else f"insert into {table} "
            c.execute(prefix + query)
        # Discard only the generated source tables in this new database.
        for name in [
            "lineitem",
            "orders",
            "customer",
            "partsupp",
            "part",
            "supplier",
            "nation",
            "region",
        ]:
            c.execute("drop table " + name)
        c.execute("checkpoint")
        print(i + 1, "of", a.chunks, round(time.perf_counter() - start, 2), "s", flush=True)
    c.execute(f"create table settings as select {a.sf} sf,{a.chunks} chunks")
    for table in sql:
        print(table, c.execute("select count(*) from " + table).fetchone())
    c.close()


if __name__ == "__main__":
    main()
