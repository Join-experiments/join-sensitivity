"""Finite regression test, independent of the certificate optimization.

Use singleton a and two values each of x, y, z, b. A state stores sets
as little bit masks. Enumerate every legal single edit including replacement.
"""

from itertools import product


def moves(mask, width):
    missing = [1 << i for i in range(width) if not mask & (1 << i)]
    present = [1 << i for i in range(width) if mask & (1 << i)]
    return (
        [mask | x for x in missing]
        + [mask ^ x for x in present]
        + [(mask ^ x) | y for x in present for y in missing]
    )


def keyed(r):
    return not (r & (r >> 2) & 3)


def stats(state):
    f, r, s, t = state

    def bit(mask, i, j):
        return (mask >> (2 * i + j)) & 1

    p = range(2)
    d = [sum(bit(t, z, b) for b in p) for z in p]
    e = [sum(bit(s, y, z) for y in p) for z in p]
    w = [sum(bit(s, y, z) * d[z] for z in p) for y in p]
    support = [sum(bit(r, x, y) * w[y] for y in p) for x in p]
    count = sum(((f >> x) & 1) * support[x] for x in p)
    covered = all(any(bit(r, x, y) for x in p) or not any(bit(s, y, z) for z in p) for y in p)
    good = covered and max(support) >= max(1, max(d), max(e))
    return count, good


def graph(with_keys):
    states = [
        p
        for p in product(range(4), range(16), range(16), range(16))
        if not with_keys or keyed(p[1])
    ]
    index = {s: i for i, s in enumerate(states)}
    summaries = [stats(s) for s in states]
    adj = []
    local = []
    for i, s in enumerate(states):
        edges = []
        for j in range(4) if with_keys else range(1, 4):
            for new in moves(s[j], 2 if j == 0 else 4):
                a = s[:j] + (new,) + s[j + 1 :]
                if a in index:
                    edges.append(index[a])
        adj.append(edges)
        if with_keys:
            local.append(max(abs(summaries[i][0] - summaries[k][0]) for k in edges))
        else:
            # F-only pivot, with F arbitrary but unchanged in preliminary edits.
            local.append(
                max(
                    abs(summaries[i][0] - summaries[index[(new,) + s[1:]]][0])
                    for new in moves(s[0], 2)
                )
            )
    selected = {s: i for i, s in enumerate(states) if summaries[i][1]}
    return adj, local, selected


def discount(g, num, den):
    # The sum of the four table capacities is at most 14. Every target
    # can be reached in that many edits by matching old and new rows.
    # Add two extra iterations and assert stabilization instead of assuming it.
    adj, values, _ = g
    for step in range(17):
        updated = [
            max(den * values[i], num * max(values[k] for k in neighbors))
            for i, neighbors in enumerate(adj)
        ]
        if step == 16:
            assert all(x * den == y for x, y in zip(values, updated))
        values = updated
    return values


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    a, b = graph(True), graph(False)
    assert len(a[0]) == 9216 and len(b[0]) == 16384
    print("States in keyed and unrestricted models", len(a[0]), len(b[0]))
    for num, den in [(1, 3), (2, 3), (9, 10), (39, 40)]:
        v, w = discount(a, num, den), discount(b, num, den)
        assert all(v[i] == w[b[2][s]] for s, i in a[2].items())
        print(f"q={num}/{den}  eligible starts matched {len(a[2])}")
