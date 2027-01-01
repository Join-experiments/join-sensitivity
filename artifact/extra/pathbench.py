"""Matched fresh-path statistics, q=39/40. One process per method and input."""

from pathlib import Path
from collections import Counter
from statistics import median
from time import perf_counter_ns
from itertools import product
from math import prod
import argparse, sys, json, subprocess, random
import psutil

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
import envelope
import workloads

GRID = 39
M = 3 * GRID
powers = [39**i * 40 ** (M - i) for i in range(M + 1)]


def get(name, folder, index):
    raw = workloads.archive(name, folder, offline=True)
    gen = workloads.inputs(name, raw)
    for i, rec in enumerate(gen):
        if i == index:
            return rec
    raise ValueError(name)


def rev(d):
    return [{(y, x) for x, y in a} for a in reversed(d)]


def mf(tab, i):
    return max(Counter(x[i] for x in tab).values(), default=0)


def degrees(db):
    f, r, s, t = db
    return mf(f, 1), mf(r, 0), mf(r, 1), mf(s, 0), mf(s, 1), mf(t, 0)


def elastic(db):
    # Dong & Yi eq. (28), path tree rooted in turn at F,R,S,T.
    a, b, c, d, e, f = degrees(db)
    roots = [(b, d, f), (a, d, f), (a, c, f), (a, c, e)]
    return max(prod(t + k for t in cs) * powers[k] for k in range(M + 1) for cs in roots)


def coeff(db):
    f, r, s, t = db
    a = mf(f, 1)
    z = Counter(k for k, _ in t)
    d = max(z.values(), default=0)
    links = envelope.groups(s)
    w = {y: sum(z[j] for j in js) for y, js in links.items()}
    C = H = 0
    for Y in set(frozenset(ys) for ys in envelope.groups(r).values()):
        H = max(H, sum(w.get(y, 0) for y in Y))
        C = max(C, max(Counter(j for y in Y for j in links.get(y, ())).values(), default=0))
    return a, d, max(w.values(), default=0), H, C


def budget(directions):
    value = 0
    for A, D, W, H, C in directions:
        for s, t in product(range(GRID + 1), repeat=2):
            for b, c in (
                ((A + s) * (W + t * D), (A + s) * (1 + t)),
                (H + s * W + t * D + s * t * D, C + s + t + s * t),
            ):
                u = max(0, GRID - b // c) if c else 0
                value = max(value, (b + c * u) * powers[s + t + u])
    return value


def residual(db):
    return budget([coeff(db), coeff(rev(db))])


def est(db):
    # Wu, Dong and Hu, Sec 4.3. Use EST without drops for every term.
    a, b, c, d, e, f = degrees(db)
    return budget([(a, f, d * f, b * d * f, max(b, e)), (f, a, c * a, e * c * a, max(b, e))])


def bracket(db):
    return tuple(int(v * powers[0]) for v in envelope.solve_grid(db, (40,))[0][2:])


def verify_est(db):
    # Independent expansion over relation subsets and complement roots.
    # Each table joins its left and right neighbor on coordinates 0 and 1.
    def co(omit):
        e = set(range(4)) - omit
        exposed = {v for j in omit for v in (j, j + 1)}

        def deg(j, r):
            pinned = exposed | {j + (j < r)}
            if {j, j + 1} <= pinned:
                return int(bool(db[j]))
            return mf(db[j], int(j + 1 in pinned))

        return max(prod(deg(j, r) for j in e) for r in omit)

    C = {frozenset(i for i in range(4) if m & (1 << i)): None for m in range(1, 16)}
    C = {k: co(k) for k in C}
    mx = 0
    for p in range(4):
        i, j, k = [idx for idx in range(4) if idx != p]

        def v(*items):
            return C[frozenset((p,) + items)]

        for s, t in product(range(40), repeat=2):
            a = v() + v(i) * s + v(j) * t + v(i, j) * s * t
            b = v(k) + v(i, k) * s + v(j, k) * t + v(i, j, k) * s * t
            u = max(0, 39 - a // b) if b else 0
            mx = max(mx, (a + b * u) * powers[s + t + u])
    return mx


def child(name, index, method, folder):
    kind, db = get(name, folder, index)
    assert all(db)
    proc = psutil.Process()
    fn = globals()[method]
    value = fn(db)
    times = []
    for _ in range(3):
        start = perf_counter_ns()
        score = fn(db)
        times.append(perf_counter_ns() - start)
        assert value == score
    peak = proc.memory_info().peak_wset if sys.platform == "win32" else None
    rec = dict(
        name=name,
        variant=kind,
        sizes=list(map(len, db)),
        method=method,
        value=value,
        samples_ns=times,
        peak_wset=peak,
    )
    if method == "est":
        assert verify_est(db) == value
    if method == "residual":
        a, d, w, x, c = coeff(db)
        b, e, v, y, _ = coeff(rev(db))
        rec["local"] = max(x, y, a * w, b * v)
        rec["top"] = max(a, d, w, v, c)
    return rec


def report(rows):
    out = []
    print("Input, variant, ES/V, EST/V, B/V, tight")
    for i in range(0, len(rows), 4):
        group = {r["method"]: r for r in rows[i : i + 4]}
        r = group["bracket"]
        lo, up, b = r["value"]
        e, f = [group[k]["value"] for k in ("elastic", "est")]
        assert b == group["residual"]["value"] and e >= b and f >= b and b >= up >= lo > 0
        ratios = [e / up, f / up, b / up]
        out.append(ratios)
        print(r["name"], r["variant"], *[round(v, 4) for v in ratios], up == lo)
    print("n", len(out), "median ratios", *[round(median(col), 5) for col in zip(*out)])
    for method in ("elastic", "est", "residual", "bracket"):
        subset = [r for r in rows if r["method"] == method]
        times = [median(r["samples_ns"]) / 1e6 for r in subset]
        mem = [r["peak_wset"] / 2**20 for r in subset if r["peak_wset"]]
        print(
            method,
            "ms and peak MiB, median and max",
            median(times),
            max(times),
            median(mem) if mem else "-",
            max(mem, default="-"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--child", nargs=3)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    if args.child:
        name, i, m = args.child
        print(json.dumps(child(name, int(i), m, args.data)))
    elif args.data:
        if not args.out:
            p.error("Specify --out when benchmarking")
        rng = random.Random(390747)
        rows = []
        for name in workloads.SOURCES:
            for i in [0, 1]:
                methods = ["elastic", "est", "residual", "bracket"]
                rng.shuffle(methods)
                for m in methods:
                    cmd = [
                        sys.executable,
                        "-I",
                        "-B",
                        str(Path(__file__).resolve()),
                        "--data",
                        str(args.data),
                        "--child",
                        name,
                        str(i),
                        m,
                    ]
                    rows.append(json.loads(subprocess.check_output(cmd, text=True)))
                args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf8")
                print(name, i, flush=True)
        report(rows)
    else:
        rows = json.loads((root / "pathbench.json").read_text(encoding="utf8"))
        assert len(rows) == 48
        report(rows)
