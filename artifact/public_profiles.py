"""Rebuild undiscounted path profiles from the six frozen public archives."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
import verify_sweep as v
from workloads import SOURCES, inputs, archive

CAP = v.H


def count(db):
    a = Counter(x for _, x in db[0])
    d = Counter(z for z, _ in db[3])
    w = Counter()
    for y, z in db[2]:
        w[y] += d[z]
    return sum(a[x] * w[y] for x, y in db[1])


def rebuild(folder):
    for name in SOURCES:
        it = inputs(name, archive(name, folder, offline=True))
        for kind, db in it:
            print(name, kind, flush=True)
            assert 0 < min(map(len, db)) and max(map(len, db)) <= 200000
            rev = [{(b, a) for a, b in r} for r in reversed(db)]
            total = count(db)
            assert total == count(rev) and total > 0
            inner, lo, up = np.maximum(v.certificates(db), v.certificates(rev))
            rs = v.residual(db)
            assert lo[0] == up[0] == rs[0] and np.all(inner <= lo) and np.all(lo <= up)
            yield dict(
                dataset=name,
                variant=kind,
                count=total,
                sizes=list(map(len, db)),
                cap=CAP,
                lower=lo.tolist(),
                upper=up.tolist(),
                residual=rs.tolist(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = list(rebuild(args.data))
    assert len(result) == 12
    args.out.write_text(
        json.dumps(result, indent=None, separators=(",", ":")) + "\n", encoding="utf8"
    )
