"""Direct elapsed time from CSR on the 20 network queries, q=39/40.
No count computation. Choose the faster residual implementation per workload.
"""

from cycle_counts import np, networks, peak
from cycle_scores import pareto, vector, scalar, analytic, closure
from degree_shortcut import stats, evaluate
from pathlib import Path
from time import perf_counter_ns
from statistics import median
import json, random, argparse, csv, gc


def residual(tables, method, prune):
    # Independently editable relations can have identical initial contents.
    # CSR matrices are known to have all entries equal to one, in canonical order.
    a = tables[0]
    same = all(
        b.shape == a.shape
        and np.array_equal(b.indptr, a.indptr)
        and np.array_equal(b.indices, a.indices)
        for b in tables[1:]
    )
    m = len(tables)
    two = []
    H = []
    for i in range(1 if same else m):
        ab = tables[i] @ tables[(i + 1) % m]
        d = peak(ab)
        two.append(d)
        if m == 3:
            H.append(d)
            continue
        c = tables[(i + 2) % m]
        if not prune:
            H.append(peak(ab @ c))
            continue
        # Every final column uses each AB entry at most once.
        bound = ab.sum(axis=1).A1
        order = np.argsort(-bound)
        h = 0
        for offset in range(0, len(order), 128):
            if bound[order[offset]] <= h:
                break
            h = max(h, peak(ab[order[offset : offset + 128]] @ c))
        H.append(h)
    coeff = (
        [[v] for v in H]
        if m == 3
        else [[v, two[(i + 1) % len(two)], two[i]] for i, v in enumerate(H)]
    )
    return method(pareto(coeff), 40)


def run(folder, data, reps):
    n = 40
    info = json.loads((folder / "cycle_counts.json").read_text())
    vals = json.loads((folder / "shortcut.json").read_text())
    timing = json.loads((folder / "cycle_timings.json").read_text())
    rng = random.Random(380147)
    for m in (3, 4):
        for name, kind, tables in networks(data, m):
            r = next(
                i
                for i, l in enumerate(info)
                if l["dataset"] == name and l["variant"] == kind and l["length"] == m
            )
            expected = vals[r][str(n)]
            methods = {"scalar": scalar, "vector": vector, "analytic": analytic}
            tm = timing[r][str(n)]["per_call_ns"]
            winner = min(methods, key=lambda key: median(tm[key]))
            actions = {
                "degree": lambda: evaluate(stats(tables), n),
                "bulk": lambda: residual(tables, methods[winner], False),
            }
            actions["closure_bulk"] = lambda: residual(tables, closure, False)
            if m == 4:
                actions["pruned"] = lambda: residual(tables, methods[winner], True)
                actions["closure_pruned"] = lambda: residual(tables, closure, True)

            def field(key):
                return "F" if key == "degree" else ("M" if key.startswith("closure_") else "B")

            for key, fn in actions.items():
                assert fn() == expected[field(key)]
            stamp = {key: [] for key in actions}
            order = list(actions)
            gc.collect()
            for _ in range(reps):
                rng.shuffle(order)
                for key in order:
                    fn = actions[key]
                    start = perf_counter_ns()
                    z = fn()
                    stamp[key].append(perf_counter_ns() - start)
                    assert z == expected[field(key)]
            yield dict(index=r, optimizer=winner, times_ns=stamp)


def rows(records, folder):
    dataset = json.loads((folder / "cycle_counts.json").read_text())
    vals = json.loads((folder / "shortcut.json").read_text())
    for rec in records:
        r = dataset[rec["index"]]
        v = vals[rec["index"]]["40"]
        t = rec["times_ns"]
        b = min(median(times) for key, times in t.items() if key in ("bulk", "pruned"))
        mtime = min(median(times) for key, times in t.items() if key.startswith("closure_"))
        d = median(t["degree"])
        yield dict(
            dataset=r["dataset"],
            variant=r["variant"],
            length=r["length"],
            n=40,
            B_ms=b / 1e6,
            M_ms=mtime / 1e6,
            closure_speed=b / mtime,
            closure_gain=v["B"] / v["M"],
            F_ms=d / 1e6,
            time_ratio=b / d,
            noise_ratio=v["B"] / v["F"],
            joint=b >= 2 * d and 4 * v["B"] >= 5 * v["F"],
            worse=v["F"] > v["B"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path(__file__).parent)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--reps", type=int, default=5)
    a = p.parse_args()
    if a.data:
        assert a.out
        recs = []
        for row in run(a.folder, a.data, a.reps):
            recs.append(row)
            a.out.with_suffix(".json").write_text(
                json.dumps(recs, indent=1) + "\n", encoding="utf8"
            )
            print(row["index"], flush=True)
    else:
        recs = json.loads((a.folder / "direct.json").read_text())
    rr = list(rows(recs, a.folder))
    assert len(rr) == 20
    if a.out:
        with a.out.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rr)
    else:
        with (a.folder / "direct.csv").open(encoding="utf8") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rr]
    for m in (3, 4):
        sample = [x for x in rr if x["length"] == m]
        print(
            m,
            "joint",
            sum(x["joint"] for x in sample),
            "worse",
            sum(x["worse"] for x in sample),
            {
                k: round(median(x[k] for x in sample), 4)
                for k in ("B_ms", "M_ms", "F_ms", "closure_speed", "time_ratio", "noise_ratio")
            },
        )
