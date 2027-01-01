"""Check the cubic-term screen on three additional SNAP networks.
Evaluate all three on copies and disjoint splits at n = 10, 40, 80, 160, 320.
A four-fifths noise ratio counts as a positive. No fit or threshold tuning.
"""

from pathlib import Path
import csv, gzip, sys, random, argparse
from hashlib import sha256
from fractions import Fraction as F

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from envelope import solve_grid

sources = {
    "Wiki-Vote": "7D3E53626E14B8B09FB3B396BECE9D481AD606BD64CEAB066349FF57D4ADA7FC",
    "ca-AstroPh": "51BF1E2CACE269B884481A8502474EFA67C0FD01D998FF7F5A154D7D3E527F27",
    "soc-Epinions1": "69A2DAB71FA5E3A0715487599FC16CA17DDC847379325A6C765BBAD6E3E36938",
}


def test(folder):
    for name, digest in sources.items():
        file = folder / (name + ".txt.gz")
        assert sha256(file.read_bytes()).hexdigest().upper() == digest
        with gzip.open(file, "rt") as f:
            arcs = {tuple(map(int, r.split())) for r in f if r.strip() and r[0] != "#"}
        if name == "ca-AstroPh":
            arcs |= {(y, x) for x, y in arcs}
        rng = random.Random(64741)
        parts = [set() for _ in range(4)]
        for row in sorted(arcs):
            parts[rng.randrange(4)].add(row)
        for variant, db in [("copies", [arcs] * 4), ("split", parts)]:
            print(name, variant, len(arcs), flush=True)
            for n, L, lo, up, B in solve_grid(db, (10, 40, 80, 160, 320)):
                # A yes is certified with the upper bound and a no with the feasible score.
                yield [name, variant, n, L, lo, up, B]


def summary(path):
    cases = []
    with path.open() as f:
        for r in csv.DictReader(f):
            n = int(r["n"])
            L = int(r["L"])
            lo, up, B = (F(r[x]) for x in ["lo", "up", "B"])
            assert L <= lo <= up <= B
            pred = ((n - 1) * F(n - 1, n) ** (n - 1)) ** 3 >= L
            verdict = "gain" if 4 * B >= 5 * up else ("no" if 4 * B < 5 * lo else "unknown")
            cases.append((r["dataset"], r["variant"], n, pred, verdict, lo == up))
    assert len(set(c[:3] for c in cases)) == len(cases) == 30
    from collections import Counter

    print(Counter(c[3:5] for c in cases), "exact", sum(c[5] for c in cases))
    print("Flagged", [c[:3] for c in cases if c[3]])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.data:
        if not a.out:
            p.error("Use --out with --data")
        with a.out.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["dataset", "variant", "n", "L", "lo", "up", "B"])
            for row in test(a.data):
                w.writerow(row)
                f.flush()
    summary(a.out or root / "diagnostic.csv")
