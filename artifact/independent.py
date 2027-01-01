"""Independent calculations. No imports from the optimized solver or its helpers."""

from collections import Counter, defaultdict


def segment(db, lo, hi):
    """Maximum count along a contiguous run of atoms, grouping on its boundary."""
    if lo == 0 or hi == 3:
        # Propagate counts from the free end toward the one boundary column.
        previous = None
        steps = range(hi + 1) if lo == 0 else range(3, lo - 1, -1)
        for i in steps:
            counts = Counter()
            for a, b in db[i]:
                if hi == 3:
                    a, b = b, a
                counts[b] += 1 if previous is None else previous[a]
            previous = counts
        return max(previous.values(), default=0)
    if lo == hi:
        return int(bool(db[lo]))  # Both columns fixed, set semantics.
    # The only remaining run is R,S. Encode each y set as a bit vector.
    # Compute the largest dot product without materializing a two-hop join.
    indices = {y: i for i, y in enumerate({b for a, b in db[1]} & {a for a, b in db[2]})}
    left, right = defaultdict(int), defaultdict(int)
    for x, y in db[1]:
        if y in indices:
            left[x] |= 1 << indices[y]
    for y, z in db[2]:
        if y in indices:
            right[z] |= 1 << indices[y]
    lhs = sorted(set(left.values()), key=int.bit_count, reverse=True)
    rhs = sorted(set(right.values()), key=int.bit_count, reverse=True)
    peak = 0
    for a in lhs:
        if a.bit_count() <= peak:
            break
        for b in rhs:
            if b.bit_count() <= peak:
                break
            peak = max(peak, (a & b).bit_count())
    return peak


def profiles(db):
    """All 15 proper subsets, including the empty product."""
    out, memo = {}, {}
    for mask in range(15):
        value, i = 1, 0
        while i < 4:
            if mask & (1 << i):
                start = i
                while i < 3 and mask & (1 << (i + 1)):
                    i += 1
                if (start, i) not in memo:
                    memo[start, i] = segment(db, start, i)
                value *= memo[start, i]
            i += 1
        out[mask] = value
    return out
