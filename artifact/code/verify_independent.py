"""Standalone exact oracle for undirected simple unions under disjoint swaps.

Run: python3 verify_independent.py > oracle_results.json
Masks are integers; bit i swaps the two endpoints of pairs[i] in B only.
"""

import hashlib
import itertools
import json
import platform
import random
import sys
from collections import Counter
from pathlib import Path


def edge(u, v):
    return (u, v) if u < v else (v, u)


def brute(n, left, right, pairs, mask):
    vertices = list(range(n))
    for i, (u, v) in enumerate(pairs):
        if mask & (1 << i):
            vertices[u], vertices[v] = vertices[v], vertices[u]
    merged = left | {edge(vertices[u], vertices[v]) for u, v in right}
    # Each edge u<v counts common neighbors strictly greater than v.
    upper = [0] * n
    for u, v in merged:
        upper[u] |= 1 << v
    return sum((upper[u] & upper[v]).bit_count() for u, v in merged)


def compile_cubic(n, left, right, pairs):
    # Compile each canonical output vertex triple independently. A support can
    # shrink even when all three vertices belong to different swap pairs.
    mate, owner = {}, {}
    for i, (u, v) in enumerate(pairs):
        mate[u], mate[v] = v, u
        owner[u] = owner[v] = i
    coeff = Counter()
    for triple in itertools.combinations(range(n), 3):
        support = sorted({owner[x] for x in triple if x in owner})
        local = []
        global_masks = []
        for local_mask in range(1 << len(support)):
            active = {j for i, j in enumerate(support) if local_mask >> i & 1}
            preimages = [mate[x] if owner.get(x) in active else x for x in triple]
            present = all(edge(triple[i], triple[j]) in left or
                          edge(preimages[i], preimages[j]) in right
                          for i, j in ((0, 1), (1, 2), (0, 2)))
            local.append(int(present))
            global_masks.append(sum(1 << j for j in active))
        for i in range(len(support)):
            bit = 1 << i
            for mask in range(len(local)):
                if mask & bit:
                    local[mask] -= local[mask ^ bit]
        coeff.update(dict(zip(global_masks, local)))
    return {k: v for k, v in coeff.items() if v}


def evaluate(n, left, right, pairs, fixture=False):
    coeff = compile_cubic(n, left, right, pairs)
    degree = max((m.bit_count() for m in coeff), default=0)
    assert degree <= 3
    direct, compiled = [], []
    for mask in range(1 << len(pairs)):
        direct.append(brute(n, left, right, pairs, mask))
        compiled.append(sum(v for k, v in coeff.items() if mask & k == k))
    assert compiled == direct
    row = dict(n=n, assignments=len(direct), edges_A=len(left), edges_B=len(right),
               pairs=pairs, degree=degree, min=min(direct), max=max(direct),
               min_mask=direct.index(min(direct)), max_mask=direct.index(max(direct)),
               output_sha256=hashlib.sha256(json.dumps(direct).encode()).hexdigest())
    if fixture:
        row.update(A=sorted(left), B=sorted(right), coefficients=sorted(coeff.items()),
                   triangle_counts_in_integer_mask_order=direct)
    return row


def main():
    triangle = {(0, 2), (2, 4), (0, 4)}
    pairs = [(0, 1), (2, 3), (4, 5)]
    cubic = evaluate(6, triangle, triangle, pairs, True)
    assert cubic["degree"] == 3 and cubic["triangle_counts_in_integer_mask_order"] == [1] + [2] * 7

    # No relabeling of B can create an edge incident with vertex 4 or 5.
    # The only triangle is created by remapping the single B edge onto (0,2).
    quadratic = evaluate(6, {(0, 4), (2, 4)}, {(1, 3)}, pairs, True)
    assert quadratic["degree"] == 2
    assert quadratic["triangle_counts_in_integer_mask_order"] == [0, 0, 0, 1] * 2

    cases = []
    disjoint_cases = []
    for n in range(6, 13):
        domain = list(itertools.combinations(range(n), 2))
        for seed in range(16):
            rng = random.Random(n * 1000 + seed)
            perm = list(range(n))
            rng.shuffle(perm)
            m = 1 + seed % (n // 2)
            switches = list(zip(perm[:2*m:2], perm[1:2*m:2]))
            pa, pb = [(0.12, 0.33), (0.5, 0.5), (0.78, 0.62), (0.3, 0.08)][seed % 4]
            a = {e for e in domain if rng.random() < pa}
            b = {e for e in domain if rng.random() < pb}
            row = evaluate(n, a, b, switches)
            row.update(seed=n*1000+seed, pA=pa, pB=pb)
            cases.append(row)
            # Partition edge-orbits between A and B. This also covers random
            # instances with within-source triangles and shared endpoints.
            group = list(range(n))
            for u, v in switches:
                group[u] = group[v] = min(u, v)
            colors = {key: rng.randrange(2) for key in sorted(
                {tuple(sorted((group[u], group[v]))) for u, v in domain})}
            def color(e):
                return colors[tuple(sorted((group[e[0]], group[e[1]])))]
            row2 = evaluate(n, {e for e in a if color(e) == 0},
                            {e for e in b if color(e) == 1}, switches)
            assert row2["degree"] <= 2
            row2.update(seed=n*1000+seed)
            disjoint_cases.append(row2)

    return dict(description="Independent exhaustive relabeling vs per-triple Boolean polynomial",
                bit_order="bit i swaps pairs[i] in B; LSB first; A is fixed",
                triples="all strictly increasing unordered output-vertex triples",
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                python=platform.python_version(), platform=platform.platform(),
                cubic_fixture=cubic, disjoint_triangle_free_sources_fixture=quadratic,
                random_cases=cases, random_orbit_disjoint=disjoint_cases,
                assignment_checks=sum(r["assignments"] for r in cases+disjoint_cases)+16,
                mismatches=0)


def real_graph_check(path):
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "/random/107/" not in row["id"]:
            continue
        a = {edge(*e) for e in row["a"]}
        b = {edge(*e) for e in row["b"]}
        counts = [brute(row["n"], a, b, row["pairs"], mask)
                  for mask in range(1 << len(row["pairs"]))]
        result.append(dict(id=row["id"], min=min(counts), max=max(counts),
                           min_mask=counts.index(min(counts)), max_mask=counts.index(max(counts)),
                           assignments=len(counts), counts=counts))
    assert len(result) == 8
    return dict(instances_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=result)


if __name__ == "__main__":
    report = main()
    if len(sys.argv) == 2:
        report["real_graph_exhaustive"] = real_graph_check(Path(sys.argv[1]))
    print(json.dumps(report, indent=2))
