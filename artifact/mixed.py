"""Mixed-policy classification and stress tests. Distinct names are indexed by position."""

from collections import Counter, deque
from itertools import combinations
from random import Random


def restricted(edges, private, fresh):
    use = Counter(x for e in edges for x in e)
    return {a for a in private if all(x not in fresh or use[x] > 1 for x in edges[a])}


def classify(edges, private, fresh):
    edges = [frozenset(e) for e in edges]
    private, fresh = set(private), set(fresh)
    rigid = restricted(edges, private, fresh)
    graph = {x: set() for e in edges for x in e}
    for e in edges:
        for v in e:
            graph[v].update(e - {v})
    best = None
    for p in sorted(private):
        for a, b in combinations(sorted(rigid - {p}), 2):
            avoid = edges[p] | (edges[a] & edges[b])
            seen = set(avoid) | edges[a]
            todo = deque((x,) for x in sorted(edges[a] - avoid))
            while todo:
                path = todo.popleft()
                if path[-1] in edges[b]:
                    size = len(edges[p] | edges[a] | edges[b])
                    item = (len(path), size, p, a, b, path)
                    if best is None or item < best:
                        best = item
                    break
                for v in sorted(graph[path[-1]] - seen):
                    todo.append(path + (v,))
                    seen.add(v)
    if best is None:
        return "polynomial", None
    return "hard", best[2:]


def decompose(e, private, fresh):
    # Test via connected components of atoms and recursive common coordinates.
    def ok(atoms, dyn):
        if len(dyn) < 2:
            return True
        side = {next(iter(atoms))}
        while True:
            vs = set().union(*(atoms[i] for i in side))
            new = side | {i for i in atoms if vs & atoms[i]}
            if new == side:
                break
            side = new
        if len(side) < len(atoms):
            return all(
                ok({i: atoms[i] for i in part}, dyn & part) for part in [side, set(atoms) - side]
            )
        common = set.intersection(*(set(atoms[i]) for i in dyn))
        return bool(common) and ok({i: a - common for i, a in atoms.items()}, dyn)

    dyn = {
        i
        for i in private
        if not ((e[i] & fresh) - set().union(*(a for j, a in enumerate(e) if j != i)))
    }
    return all(ok({i: a - e[p] for i, a in enumerate(e) if i != p}, dyn - {p}) for p in private)


def probe(e, private, fresh, stats):
    label, ob = classify(e, private, fresh)
    if (label == "polynomial") != decompose(e, private, fresh):
        raise AssertionError((e, private, fresh, label, ob))
    stats[label] += 1
    if label != "hard" or not fresh:
        return
    p, a, b, path = ob
    u = e[p] | e[a] | e[b]
    inside = set(path[1:-1])
    w = set().union(*e) - u - inside
    rigid = restricted(e, private, fresh)
    if inside & u or any(inside & e[i] for i in rigid):
        raise AssertionError(("interior", e, ob))
    if any(inside & e[i] for i in private):
        stats["editable_interior"] += 1
    for j in private - {p, a, b}:
        if w & e[j]:
            continue
        if not e[j] <= u:
            raise AssertionError(("unexpected pivot", e, ob, j))
        ends = e[j] & {path[0], path[-1]}
        if len(ends) == 2:
            stats["both_endpoints"] += 1
        else:
            other = [i for i in (p, a, b) if i != (a if path[0] in ends else b if ends else p)]
            if u != e[j] | e[other[0]] | e[other[1]]:
                raise AssertionError(("coverage", e, ob, j))


def main():
    rng = Random(64741)
    stats = Counter()
    for _ in range(12000):
        n = rng.randrange(4, 10)
        verts = list(range(n))
        fresh = {v for v in verts if rng.randrange(2)}
        e = []
        private = set()
        pool = list(combinations(verts, 2))
        for pair in rng.sample(pool, rng.randint(2, min(len(pool), 10))):
            if rng.randrange(4):
                private.add(len(e))
            e.append(set(pair))
        for k in range(rng.randrange(1, 6)):
            extra = set(rng.sample(verts, rng.randint(1, 4)))
            if rng.randrange(2):
                private.add(len(e))
                if len(extra) > 1:
                    extra.add(n + k)
                    fresh.add(n + k)
            e.append(extra)
        if not private:
            private.add(0)
        probe(e, private, fresh, stats)
    # Direct competition and a chain with both links privately editable.
    for pivot in [{0}, {0, 1}, {0, 1, 8}]:
        for left, right in [({3}, {5}), ({3, 6}, {5, 7})]:
            for policy in [set(range(10)), {0, 2, 3, 6, 7, 8}, {0, 6, 7, 8}]:
                edges = [pivot, {2, 3}, {4, 5}, {2, 4}, left, right]
                probe(edges, {0, 1, 2, 3}, policy, stats)
    probe([{0}, {1}, {2}, {1, 3, 4}, {2, 3, 5}], set(range(5)), set(range(6)), stats)
    if not (stats["both_endpoints"] and stats["editable_interior"]):
        raise AssertionError(stats)
    print(dict(stats))


if __name__ == "__main__":
    main()
