"""Post hoc shortcut. It uses only marginal degree summaries, without two-hop products."""

from pathlib import Path
from statistics import median
from time import perf_counter_ns
import csv, json, argparse
from cycle_counts import np, workloads
from cycle_scores import GRID, weights, score_inputs


def stats(mats):
    return [
        (np.diff(a.indptr).astype(np.int64), np.bincount(a.indices, minlength=a.shape[1]))
        for a in mats
    ]


def ordered(d):
    return np.r_[np.int64(0), np.cumsum(np.sort(d)[::-1], dtype=np.int64)]


def degprod(v, n):
    h = n - 1
    w = weights(n)

    def j(x):
        return max(0, h - x)

    best = 0
    for i in range(4):
        A = int(v[i][0].max())
        B = int(v[(i + 2) % 4][1].max())
        best = max(best, (A + j(A)) * (B + j(B)) * w[j(A) + j(B)])
    return best


def evaluate(v, n):
    w = weights(n)
    h = n - 1
    if len(v) == 3:
        k = max(min(int(v[i][0].max()), int(v[(i + 1) % 3][1].max())) for i in range(3))
        j = max(0, h - k)
        return (k + j) * w[j]

    def side(prefix, a):
        ans = 0
        for s in range(h + 1):
            count = int(prefix[min(a + s, len(prefix) - 1)])
            t = max(0, h - count)
            ans = max(ans, (count + t) * w[s + t])
            if a + s >= len(prefix) - 1:
                break
        return ans

    ans = 0
    for i in range(4):
        A = int(v[i][0].max())
        B = int(v[(i + 2) % 4][1].max())
        R, C = v[(i + 1) % 4]
        j = max(0, h - A)
        k = max(0, h - B)
        ans = max(ans, min((A + j) * (B + k) * w[j + k], side(ordered(R), A), side(ordered(C), B)))
    return ans


def bench(mats, rec, n):
    # Convert the materialized relations to row/column degree arrays inside every timed call.
    def run():
        return evaluate(stats(mats), n)

    F = run()
    ans = []
    for _ in range(9):
        start = perf_counter_ns()
        val = run()
        ans.append(perf_counter_ns() - start)
        assert val == F
    simple = degprod(stats(mats), n) if len(mats) == 4 else None
    p, M, B, S = score_inputs(rec, n)
    low = weights(n)[0] * max(x[0] for x in p)
    assert F >= low and (not S or F >= S) and (not simple or F <= simple)
    return dict(F=F, M=M, B=B, S=S, simple=simple, times_ns=ans)


def results(data, folder):
    recs = json.loads((folder / "cycle_counts.json").read_text(encoding="utf8"))
    times = json.loads((folder / "cycle_timings.json").read_text(encoding="utf8"))
    sql = json.loads((folder / "domestic.json").read_text(encoding="utf8"))
    for idx, (r, batch) in enumerate(zip(recs, data)):
        common = median(r["times_ns"]["common"])
        # Offer both slower methods the faster grouping time on domestic inputs.
        if idx >= 22:
            comp = sql[idx - 22]
            assert all(r[k] == comp[k] for k in ("coeff", "count", "sizes", "variant"))
            common = min(common, median(comp["times_ns"]["common"]))
        for n in GRID:
            raw = batch[str(n)]
            M, B, F, S = [raw[k] for k in ("M", "B", "F", "S")]
            _, Mc, Bc, Sc = score_inputs(r, n)
            assert (M, B, S) == (Mc, Bc, Sc)
            ftime = median(raw["times_ns"])
            t = times[idx][str(n)]["per_call_ns"]
            btime = common + min(median(t["scalar"]), median(t["vector"]), median(t["analytic"]))
            mtime = common + median(t["closure"])
            yield dict(
                length=r["length"],
                dataset=r["dataset"],
                variant=r["variant"],
                n=n,
                B_over_F=B / F,
                M_over_F=M / F,
                F_over_S=F / S if S else "",
                simple_over_F=raw["simple"] / F if raw["simple"] else "",
                Btime_over_Ftime=btime / ftime,
                Mtime_over_Ftime=mtime / ftime,
                fast_us=ftime / 1000,
                joint_win=4 * B >= 5 * F and btime >= 2 * ftime,
                worse=F > B,
                equal_B=F == B,
                equal_M=F == M,
            )


def report(rows):
    for m in (3, 4):
        for n in GRID:
            sub = [x for x in rows if x["length"] == m and x["n"] == n]
            assert len(sub) == 12
            print(
                m,
                n,
                "win",
                sum(x["joint_win"] for x in sub),
                "worse",
                sum(x["worse"] for x in sub),
                "B/F, M/F, Btime/Ftime",
                *[
                    round(median(x[k] for x in sub), 3)
                    for k in ("B_over_F", "M_over_F", "Btime_over_Ftime")
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path)
    p.add_argument("--extension", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--folder", type=Path, default=Path(__file__).parent)
    args = p.parse_args()
    if args.data:
        assert args.out
        recs = json.loads((args.folder / "cycle_counts.json").read_text(encoding="utf8"))
        data = []
        for i, (name, kind, mats) in enumerate(workloads(args.data, args.extension)):
            rec = recs[i]
            assert (
                rec["dataset"] == name
                and rec["variant"] == kind
                and rec["sizes"] == [a.nnz for a in mats]
            )
            data.append({str(n): bench(mats, rec, n) for n in GRID})
        args.out.with_suffix(".json").write_text(
            json.dumps(data, indent=1) + "\n", encoding="utf8"
        )
    else:
        data = json.loads((args.folder / "shortcut.json").read_text(encoding="utf8"))
    assert len(data) == 24
    rr = list(results(data, args.folder))
    if args.out:
        with args.out.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rr)
    else:
        with (args.folder / "shortcut.csv").open(encoding="utf8") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rr]
    report(rr)
