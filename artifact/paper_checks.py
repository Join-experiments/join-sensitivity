"""Recompute the numbers printed in Tables 2 and 3 from the archived records.

Use Decimal.exp rather than the interval code of calibrate.py. The latter
establishes exact certificates. This check independently tests the units,
selection of rows, exponents and rounding at the reported precision.
"""

import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent


def records(name):
    with (DATA / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def calibration():
    rows = records("calibration.csv")
    extra = records("extra/scale10.csv")
    assert len(rows) == 162 and len(extra) == 18
    profiles = {}
    for name in ("orders", "public_profiles"):
        for row in json.loads((DATA / f"{name}.json").read_text()):
            profiles[row["dataset"], row["variant"]] = row

    error = {}
    ties = gains = 0
    for row in rows + extra:
        setting = row["setting"]
        if setting.startswith("laplace"):
            delta = Decimal(setting.removeprefix("laplace"))
            beta = Decimal("0.4") / (2 / delta).ln()
        else:
            beta = Decimal(setting.removeprefix("beta"))
        q = (-beta).exp()
        assert int(row["q_low_num"]) <= q * int(row["q_den"]) <= int(row["q_high_num"])

        key = row["dataset"], row["variant"]
        exact = int(row["feasible_v"]) * q ** int(row["feasible_k"])
        residual = int(row["B_v"]) * q ** int(row["B_k"])
        assert exact == int(row["upper_v"]) * q ** int(row["upper_k"])
        if key in profiles:
            weights = [q**i for i in range(len(profiles[key]["lower"]))]
            for field, target in [("lower", exact), ("upper", exact), ("residual", residual)]:
                best = max(v * w for v, w in zip(profiles[key][field], weights, strict=True))
                assert best == target, (key, field, setting)
            ties += exact == residual
            gains += 5 * exact <= 4 * residual

        if setting == "laplace1e-7":
            # epsilon = 0.8. Convert the expected absolute error to percent.
            n = int(row["count"])
            error[n] = tuple(f"{250 * score / n:.3f}" for score in (residual, exact))

    assert len(profiles) == 18 and (ties, gains) == (76, 57)
    expected = {
        56819: ("19.166", "5.089"),
        475663: ("2.292", "0.608"),
        4617163: ("0.236", "0.063"),
        45662494: ("0.024", "0.006"),
        5711844234: ("0.156", "0.156"),
        693136: ("4.025", "2.525"),
        119037: ("14.429", "10.807"),
        9177: ("288.755", "200.742"),
    }
    for n, pair in expected.items():
        assert error[n] == pair, (n, error[n], pair)
    plans = records("capacity.csv")
    assert Counter(row["pivot"] for row in plans) == {"F": 40, "R": 32}
    assert all(int(row["add_T"]) == 0 for row in plans)
    keys = records("keys/certificates.csv")
    assert len(keys) == 54
    assert (
        sum(row["certified"] == "True" for row in keys)
        + sum(row["key_certified"] == "True" for row in extra)
        == 52
    )
    print("162 calibration settings, eight Table 2 rows and 72 supplier plans matched.")


def measurements():
    paths = defaultdict(dict)
    for row in json.loads((DATA / "extra/pathbench.json").read_text()):
        paths[row["name"], row["variant"]][row["method"]] = row
    assert len(paths) == 12
    expected = {
        "elastic": ("15.44", "44.9", "42.5"),
        "est": ("9.17", "51.4", "42.3"),
        "residual": ("1.16", "445.2", "54.9"),
        "bracket": ("1.00", "1455.6", "55.8"),
    }
    for method, summary in expected.items():
        ratios, times, memory = [], [], []
        for run in paths.values():
            lo, hi, residual = run["bracket"]["value"]
            assert lo == hi and residual == run["residual"]["value"]
            sample = run[method]
            ratios.append(1 if method == "bracket" else sample["value"] / lo)
            times.append(median(sample["samples_ns"]) / 1e6)
            memory.append(sample["peak_wset"] / 2**20)
        actual = f"{median(ratios):.2f}", f"{median(times):.1f}", f"{median(memory):.1f}"
        assert actual == summary, (method, actual)
    for size, target in [("3", "8.35"), ("4", "8.11")]:
        panel = [
            row
            for row in records("cycle_scores.csv")
            if row["n"] == "40" and row["length"] == size
        ]
        assert len(panel) == 12
        assert f"{median(float(row['ratio']) for row in panel):.2f}" == target
    print("Table 3 measurements and both cycle medians matched.")


def edge_cases():
    from path4 import solve
    from smooth_path import smooth

    # The observed maximum in Section 8.4 only applies to its discount grid.
    db = [set(), set(), {(0, 1)}, {(0, 0)}]
    for q, expected_ratio in [
        (Fraction(1, 2), Fraction(3, 2)),
        (Fraction(63, 100), Fraction(100, 63)),
    ]:
        bounds = smooth(db, q)
        direct = solve(db, q, prune=False)
        assert bounds[0] == expected_ratio * direct["exact"]
        assert solve(db, q, monotone=True)["exact"] == direct["exact"]

    # Section 5.1 uses a large clone count. Test its parameters without
    # constructing a graph or converting an integer to floating point.
    for k in range(1, 129):
        copies = 1 << (4 * k)
        horizon = 2 * k * copies
        floor_log = horizon.bit_length() - 1
        assert (copies - 1) * floor_log >= horizon
        discount = Fraction(2 * horizon - 1, 2 * horizon + 1)
        assert (discount.denominator - 1) // (discount.denominator - discount.numerator) == horizon
    print("Discount boundary and logarithmic capacity checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    with localcontext() as context:
        context.prec = 70
        calibration()
    measurements()
    edge_cases()
