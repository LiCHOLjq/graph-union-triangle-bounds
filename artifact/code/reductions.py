"""Exhaust the small Max-Cut gadgets and an eight-vertex Walsh counterexample."""
import argparse
import json
from itertools import combinations
from pathlib import Path


def count(a, b, k, x):
    def mapped(i):
        return i ^ ((x >> (i // 2)) & 1) if i < 2 * k else i
    edges = {tuple(sorted(e)) for e in a}
    edges.update(tuple(sorted((mapped(i), mapped(j)))) for i, j in b)
    upper = {}
    for i, j in edges:
        upper[i] = upper.get(i, 0) | (1 << j)
    return sum((upper[i] & upper.get(j, 0)).bit_count() for i, j in edges)


def check_gadgets():
    counts = []
    for n in range(6):
        possible = list(combinations(range(n), 2))
        graphs = 1 << len(possible)
        for graph in range(graphs):
            edges = [e for j, e in enumerate(possible) if graph >> j & 1]
            b = [(2*i, 2*j + 1) for i, j in edges]
            gadgets = [[], []]
            for t, (i, j) in enumerate(edges):
                for flip, a in enumerate(gadgets):
                    for s in (0, 1):
                        anchor = 2*n + 2*t + s
                        a.extend([(anchor, 2*i + s), (anchor, 2*j + (s ^ flip))])
            for x in range(1 << n):
                cut = sum(((x >> i) ^ (x >> j)) & 1 for i, j in edges)
                if [count(a, b, n, x) for a in gadgets] != [cut, len(edges) - cut]:
                    raise ValueError((n, graph, x))
        counts.append(dict(vertices=n, graphs=graphs, assignments=graphs * (1 << n)))
    return dict(by_n=counts, total_graphs=sum(r["graphs"] for r in counts),
                assignments=sum(r["assignments"] for r in counts),
                identities_checked=2 * sum(r["assignments"] for r in counts))


def check_walsh():
    a = [(0, 4), (1, 3), (0, 3), (1, 7), (5, 6), (1, 5)]
    b = [(2, 4), (1, 2), (1, 3), (3, 5), (3, 6)]
    truth = [count(a, b, 4, x) for x in range(16)]
    # Direct character sums, so the check is independent of fast transforms.
    chi = lambda s, x: (-1) ** ((s & x).bit_count() % 2)
    coefs = {s: sum(chi(s, x)*v for x, v in enumerate(truth))
             for s in range(16) if s.bit_count() <= 2}
    predicted = [sum(v*chi(s, x) for s, v in coefs.items()) for x in range(16)]
    minimizers = [x for x in range(16) if predicted[x] == min(predicted)]
    if min(truth) != 1 or minimizers != [4, 7] or [truth[i] for i in minimizers] != [2, 2]:
        raise ValueError("Witness failed.")
    return dict(a=a, b=b, pairs=[[2*i, 2*i+1] for i in range(4)], truth=truth,
                projected_numerators=predicted, denominator=16, minimizers=minimizers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = dict(max_cut=check_gadgets(), quadratic_witness=check_walsh())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
