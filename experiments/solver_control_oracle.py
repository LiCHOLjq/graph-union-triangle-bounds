"""Enumerate six Max-Cut controls with integer arithmetic and verify their witnesses.

Only the Python standard library is required. The low bit of a mask is vertex 0.
"""

import argparse
import json
import random
from itertools import combinations
from pathlib import Path


def cycle(vertices, offset=0):
    return [(offset+i, offset+(i+1)%vertices) for i in range(vertices)]


def graphs():
    for n in (5,9):
        yield f"cut/cycle-{n}", n, cycle(n)
    yield "cut/three-cycles-5", 15, [edge for start in (0,5,10) for edge in cycle(5,start)]
    yield "cut/complete-9", 9, list(combinations(range(9),2))
    for seed in (20261101,20261102):
        rng = random.Random(seed)
        edges = [edge for edge in combinations(range(24),2) if rng.random()<0.25]
        yield f"cut/gnp-24-025-{seed}", 24, edges


def cut_size(edges, mask):
    return sum(((mask>>i) ^ (mask>>j)) & 1 for i,j in edges)


def enumerate_cuts(vertices, edges, block_size=1<<14):
    # Complementary assignments induce identical cuts. Fix vertex 0 to side 0.
    states = 1 << (vertices-1)
    adjacent = [0]*vertices
    for i,j in edges:
        adjacent[i] |= 1<<j
        adjacent[j] |= 1<<i
    degrees = [neighbors.bit_count() for neighbors in adjacent]
    cut = mask = 0
    low = high = low_mask = high_mask = 0
    low_count = high_count = 1
    blocks_checked = 0
    for step in range(1,states):
        # Gray-code step flips one of vertices 1..n-1.
        vertex = (step & -step).bit_length()
        bit = 1<<vertex
        ones = (adjacent[vertex] & mask).bit_count()
        change = degrees[vertex] - 2*ones
        cut += -change if mask & bit else change
        mask ^= bit
        if cut < low:
            low, low_mask, low_count = cut, mask, 1
        elif cut == low:
            low_count += 1
        if cut > high:
            high, high_mask, high_count = cut, mask, 1
        elif cut == high:
            high_count += 1
        if (step+1)%block_size==0 or step==states-1:
            expected_mask = (step ^ (step>>1)) << 1
            if mask!=expected_mask or cut!=cut_size(edges,mask):
                raise ValueError(f"Gray-code cross-check failed at state {step}")
            blocks_checked += 1
    if low!=cut_size(edges,low_mask) or high!=cut_size(edges,high_mask):
        raise ValueError("Endpoint witness recount failed")
    return dict(enumerated=states, fixed_zero_vertex=0, block_size=block_size,
                block_end_recounts=blocks_checked, minimum=low, maximum=high,
                minimum_mask=low_mask, maximum_mask=high_mask,
                full_domain_minimizers=2*low_count, full_domain_maximizers=2*high_count)


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-results",type=Path,default=directory/"solver_results.jsonl")
    parser.add_argument("--output",type=Path,default=directory/"solver_control_oracle.jsonl")
    args = parser.parse_args()
    with args.solver_results.open(encoding="utf-8") as source:
        reference = {r["id"]:r for r in map(json.loads,source) if r["cohort"]=="control"}
    rows = []
    for name,n,raw_edges in graphs():
        edges = sorted(tuple(sorted(e)) for e in raw_edges)
        result = enumerate_cuts(n,edges)
        for side,endpoint in (("min","minimum"),("max","maximum")):
            saved = reference[name]["milp"][side]
            if result[endpoint]!=cut_size(edges,int(saved["mask"])) or saved["witness"]!=result[endpoint]:
                raise ValueError(f"Independent enumeration differs from MILP for {name} {side}")
        rows.append(dict(id=name,vertices=n,edge_count=len(edges),edges=edges,
                         **result,milp_witnesses_recounted=True))
        print(name,result["minimum"],result["maximum"],flush=True)
    if {r["id"] for r in rows}!=set(reference):
        raise ValueError("The archived and enumerated control sets differ")
    args.output.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")


if __name__=="__main__":
    main()
