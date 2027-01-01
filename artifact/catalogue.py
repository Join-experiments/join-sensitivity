"""Exhaustive catalogue separation on all 3-by-3 bipartite graphs.
Enumerate all preliminary subsets and scan all pivot marginals directly.
"""

from itertools import combinations, product
from fractions import Fraction as F
import json, argparse
from pathlib import Path


def check():
    def bits(mask, n):
        return {i for i in range(n) if mask & (1 << i)}

    def has_biclique(edges, k):
        sides = list(combinations(range(3), k))
        return any(all(e in edges for e in product(l, r)) for l, r in product(sides, repeat=2))

    rows = states = found = 0
    for mask in range(512):
        E = {divmod(i, 3) for i in bits(mask, 9)}
        S = E | {(i, 3) for i in range(4)} | {(3, i) for i in range(4)}
        # R,T are represented by their vertex sets, F by a presence bit.
        # S pivot is arbitrary, including a missing graph edge.
        profile = [0] * 8
        for chosen in range(128):
            R = bits(chosen, 3) | {3}
            T = bits(chosen >> 3, 3) | {3}
            active = bool(chosen & 64)
            f = sum((y, z) in S for y in R for z in T)
            r = max(sum((y, z) in S for z in T) for y in range(4)) if active else 0
            s = int(active and bool(R) and bool(T))
            t = max(sum((y, z) in S for y in R) for z in range(4)) if active else 0
            j = chosen.bit_count()
            profile[j] = max(profile[j], f, r, s, t)
            states += 1
        for k in (1, 2, 3):
            side = k + 1
            q = F(2 * side - 1, 2 * side + 1)
            threshold = side**2 * q ** (2 * side - 2)
            opt = max(v * q**i for i, v in enumerate(profile))
            assert opt <= threshold and (opt == threshold) == has_biclique(E, k)
            found += int(opt == threshold)
            rows += 1
    return dict(graphs=512, states=states, decisions=rows, yes=found, no=rows - found)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    out = p.parse_args().out
    result = check()
    if out:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    print(result)
