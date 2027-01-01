"""Independent replays of the stored evidence. Python 3.11+, standard library.
Run without -O. These checks do not build marginals from raw inputs.
"""

from pathlib import Path
from fractions import Fraction as Q
from statistics import median
from math import isclose
import csv, json

root = Path(__file__).resolve().parent


def records(name):
    with (root / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def key(r):
    return r["dataset"], r["variant"]


def cycles():
    data, values = read("cycle_counts.json"), read("shortcut.json")
    rows = {(int(x["length"]), key(x), int(x["n"])): x for x in records("cycle_scores.csv")}
    assert len(rows) == 96
    edits = {key(x): x for x in records("triangle_corrections.csv")}
    assert set(edits) == {
        (d, v) for d in ["GrQc", "Gnutella", "HepTh"] for v in ["copies", "split"]
    }
    tri = squares = corrections = 0
    for a, v in zip(data, values, strict=True):
        m = a["length"]
        for n in [10, 40, 80, 320]:
            r = rows[m, key(a), n]
            b = v[str(n)]
            assert isclose(float(r["ratio"]), b["B"] / b["M"], rel_tol=1e-13)
            h = n - 1
            scale = n ** (3 * h)
            if m == 3:
                # Direct scan, independent of the two-phase optimizer.
                best = max(
                    max(min(i + k, (d + k) // 2) for i, d in a["pairs"])
                    * (n - 1) ** k
                    * n ** (3 * h - k)
                    for k in range(2 * h + 1)
                )
                assert b["S"] == best
                assert isclose(float(r["C_over_S"]), b["M"] / best, rel_tol=1e-13)
                assert isclose(float(r["B_over_S"]), b["B"] / best, rel_tol=1e-13)
                assert (r["certified_exact"] == "True") == (b["M"] == best)
                if n == 320 and key(a) in edits:
                    t = edits[key(a)]
                    assert Q(t["old_S"]) < Q(best, scale)
                    assert abs(Q(t["corrected_S"]) - Q(best, scale)) <= Q(1, 2 * 10**12)
                    for z in ("B", "M", "F"):
                        assert abs(Q(t["corrected_" + z + "_over_S"]) - Q(b[z], best)) <= Q(
                            1, 2 * 10**12
                        )
                    corrections += 1
                tri += 1
            elif n == 40:
                # All 4 pivots, with repeated coefficient tuples left intact.
                w = [39**k * 40 ** (117 - k) for k in range(118)]
                old = new = 0
                assert len(a["coeff"]) == 4
                for H, left, right in a["coeff"]:
                    for s in range(40):
                        for t in range(40):
                            for u in range(40):
                                y = H + left * s + t + right * u + s * t + s * u + t * u
                                new = max(new, y * w[s + t + u])
                                old = max(old, (y + s * t * u) * w[s + t + u])
                assert (old, new) == (b["B"], b["M"])
                squares += 1
    assert (tri, corrections, squares) == (48, 6, 12)
    print("48 triangle optima, 6 corrections and 12 four-cycle B/M budget grids verified")


def paths():
    profiles = {key(a): a for name in ("public_profiles.json", "orders.json") for a in read(name)}
    path = records("calibration.csv")
    assert len(profiles) == 18 and len(path) == len({(key(a), a["setting"]) for a in path}) == 162
    endpoints = fields = 0
    for r in path:
        p = profiles[key(r)]
        assert p["count"] == int(r["count"])
        d = int(r["q_den"])
        ql, qh = [int(r["q_" + k + "_num"]) for k in ("low", "high")]
        assert 0 < ql <= qh < d and qh * (p["cap"] + 1) <= p["cap"] * d
        for col, name in [("feasible", "lower"), ("upper", "upper"), ("B", "residual")]:
            v, j = int(r[col + "_v"]), int(r[col + "_k"])
            profile = p[name]
            assert profile[j] == v
            for q in ql, qh:
                # Compare all terms with the purported winner by cross multiplication.
                assert all(
                    c * q ** max(0, k - j) * d ** max(0, j - k)
                    <= v * q ** max(0, j - k) * d ** max(0, k - j)
                    for k, c in enumerate(profile)
                )
                endpoints += 1
        assert (r["feasible_v"], r["feasible_k"]) == (r["upper_v"], r["upper_k"])

        def val(s, n):
            return int(r[s + "_v"]) * Q(n, d) ** int(r[s + "_k"])

        lo, hi = val("feasible", ql), val("upper", qh)
        bl, bh = val("B", ql), val("B", qh)
        grid = Q(1, 10**16)
        checks = [
            ("S_low", lo, -1),
            ("S_high", hi, 1),
            ("B_low", bl, -1),
            ("B_high", bh, 1),
            ("ratio_min", max(1, bl / hi), -1),
            ("ratio_max", bh / lo, 1),
        ]
        if r["setting"].startswith("laplace"):
            c = Q(250, p["count"])
            checks += [
                ("S_MAE_pct_low", c * lo, -1),
                ("S_MAE_pct_high", c * hi, 1),
                ("B_MAE_pct", c * bh, 1),
            ]
        for name, z, sign in checks:
            assert 0 <= sign * (Q(r[name]) - z) < grid
            fields += 1
    assert (endpoints, fields) == (972, 1080)
    print(
        "162 path certificates, 972 endpoint comparisons and 1080 directed decimal fields verified"
    )


def timings():
    rows = records("direct.csv")
    cases = read("cycle_counts.json")
    scores = read("shortcut.json")
    t = read("direct.json")
    assert len(t) == len(rows) == len({r["index"] for r in t}) == 20
    total = 0
    stress = []
    for p, r in zip(t, rows, strict=True):
        v = p["index"]
        a = p["times_ns"]
        assert key(cases[v]) == key(r) and cases[v]["length"] == int(r["length"])
        assert all(len(x) == 5 and min(x) > 0 for x in a.values())
        total += sum(map(len, a.values()))
        b = min(median(a[k]) for k in a if k in {"pruned", "bulk"})
        m = min(median(a[k]) for k in a if k.startswith("closure_"))
        f = median(a["degree"])
        z = scores[v]["40"]
        # Most favorable recorded B latency against the slowest recorded F latency.
        margin = min(y for k in ("bulk", "pruned") for y in a.get(k, [])) / max(a["degree"])
        stress.append((margin, 5 * z["F"] <= 4 * z["B"]))
        assert [float(r[k]) for k in ["B_ms", "M_ms", "F_ms", "time_ratio", "closure_speed"]] == [
            b / 1e6,
            m / 1e6,
            f / 1e6,
            b / f,
            b / m,
        ]
        assert (
            float(r["noise_ratio"]) == z["B"] / z["F"]
            and float(r["closure_gain"]) == z["B"] / z["M"]
        )
        assert (r["worse"] == "True") == (z["F"] > z["B"])
        assert (r["joint"] == "True") == (2 * f <= b and 5 * z["F"] <= 4 * z["B"])
    assert total == 400
    print(
        "Fastest B over slowest F, min and median",
        round(min(x for x, _ in stress), 3),
        round(median(x for x, _ in stress), 3),
        "at least twice",
        sum(x >= 2 for x, _ in stress),
        "joint",
        sum(x >= 2 and hit for x, hit in stress),
    )
    for m in ["3", "4"]:
        g = [r for r in rows if r["length"] == m]
        assert len(g) == 10
        print(
            m,
            "edges",
            {
                k: round(median(float(r[k]) for r in g), 4)
                for k in ("B_ms", "M_ms", "F_ms", "closure_speed", "time_ratio")
            },
        )
    print(
        "400 observations, paired B/F median",
        round(median(float(r["time_ratio"]) for r in rows), 4),
        "M slower",
        sum(float(r["closure_speed"]) < 1 for r in rows),
        "joint",
        sum(r["joint"] == "True" for r in rows),
        "F worse",
        sum(r["worse"] == "True" for r in rows),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cycles()
    paths()
    timings()
