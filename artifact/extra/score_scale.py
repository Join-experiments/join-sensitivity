"""Apply the existing profile and calibration algorithms to the two new projections."""

import json, csv, sys, argparse
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
sys.path.insert(0, str(root.parent / "keys"))
import orders, calibrate, certify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--folder", type=Path, default=root)
    opt = p.parse_args()
    source = json.loads((root.parent / "orders.json").read_text())
    test = json.loads((opt.folder / "probe.json").read_text())
    for r in test["rows"]:
        orig = next(
            x for x in source if (x["variant"], x["dataset"]) == (r["variant"], r["dataset"])
        )
        assert orig["count"] == r["count"] and orig["metrics"] == r["metrics"]
    print("All scale 0.1 control metrics agree")
    data = json.loads((opt.folder / "scale10.json").read_text())
    specs = list(certify.discounts())
    rows = []
    for m in data["rows"]:
        lo, up, b = np.maximum(*(orders.profiles(d) for d in m["metrics"]))
        m.update(lower=lo.tolist(), upper=up.tolist(), residual=b.tolist(), cap=orders.H)
        for i, setting in enumerate(calibrate.grid()):
            z = calibrate.evaluate(m, *setting)
            k = certify.assess(m["keys"], *specs[i])
            assert k["setting"] == z["setting"] and z["exact"]
            z.update(
                {
                    "key_" + n: v
                    for n, v in k.items()
                    if n not in ("workload", "scale", "count", "setting")
                }
            )
            rows.append(z)
            if z["setting"].startswith("laplace"):
                print(
                    m["dataset"],
                    z["setting"],
                    m["count"],
                    z["B_MAE_pct"],
                    z["S_MAE_pct_high"],
                    k["certified"],
                    k["laplace_error_pct_low"],
                    k["laplace_error_pct_high"],
                )
    print("Keyed certificates", sum(x["key_certified"] for x in rows), "of", len(rows))
    if opt.out:
        with opt.out.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with (root / "scale10.csv").open(encoding="utf8") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rows]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    main()
