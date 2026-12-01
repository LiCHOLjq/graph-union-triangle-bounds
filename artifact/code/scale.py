"""Secondary, capped variable-elimination experiment. Run on Linux:

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 300s python3 scale.py instances.jsonl results.jsonl scale_results.jsonl
"""

import argparse
import json
import random
import resource
from collections import Counter
from pathlib import Path
from time import perf_counter

resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
import numpy as np

from solve import compile_factors, recount, transform


WIDTH_LIMIT = 18       # Number of remaining variables in a bucket.
ADD_LIMIT = 80_000_000  # Conservative dense element-addition budget for both passes.


def polynomial(row):
    tables, _ = compile_factors(row)
    result = Counter()
    for scope, (union, _) in tables.items():
        values = list(union)
        transform(values, inverse=True)
        for mask, weight in enumerate(values):
            if weight:
                term = tuple(v for i, v in enumerate(scope) if mask >> i & 1)
                result[term] += weight
    return {s: w for s, w in result.items() if w}


def schedule(poly, m):
    adjacency = {v: set() for v in range(m)}
    active = [set(scope) for scope in poly if scope]
    for scope in active:
        for v in scope:
            adjacency[v].update(scope - {v})
    steps = []
    while adjacency:
        def priority(v):
            nb = adjacency[v]
            missing = sum(len(nb - adjacency[w]) - 1 for w in nb) // 2
            return missing, len(nb), v
        v = min(adjacency, key=priority)
        neighbors = tuple(sorted(adjacency.pop(v)))
        count = sum(v in term for term in active)
        active = [term for term in active if v not in term]
        if neighbors:
            active.append(set(neighbors))
        for w in neighbors:
            adjacency[w].discard(v)
            adjacency[w].update(t for t in neighbors if t != w)
        steps.append((v, neighbors, count))
    return steps


def optimize(poly, steps, maximize):
    constant = poly.get((), 0)
    factors = []
    for scope, weight in poly.items():
        if scope:
            table = np.zeros((2,) * len(scope), dtype=np.int64)
            table[(1,) * len(scope)] = weight
            factors.append((scope, table))
    back = []
    for v, neighbors, _ in steps:
        scope = tuple(sorted((v,) + neighbors))
        total = np.zeros((2,) * len(scope), dtype=np.int64)
        keep = []
        for sub, table in factors:
            if v in sub:
                total += table.reshape(tuple(2 if x in sub else 1 for x in scope))
            else:
                keep.append((sub, table))
        axis = scope.index(v)
        z, o = np.moveaxis(total, axis, 0)
        select = o > z if maximize else o < z
        reduced = np.maximum(z, o) if maximize else np.minimum(z, o)
        if neighbors:
            keep.append((neighbors, reduced))
        else:
            constant += int(reduced)
        back.append((v, neighbors, select))
        factors = keep
    mask = 0
    for v, neighbors, select in reversed(back):
        if select[tuple((mask >> i) & 1 for i in neighbors)]:
            mask |= 1 << v
    return constant, mask


def evaluate(row, known):
    start = perf_counter()
    poly = polynomial(row)
    steps = schedule(poly, len(row["pairs"]))
    compile_s = perf_counter() - start
    width = max(len(neighbors) for _, neighbors, _ in steps)
    additions = sum(2 * count * (1 << (1 + len(neighbors))) for _, neighbors, count in steps)
    out = dict(id=row["id"], bits=len(steps), pairs=row["pairs"], nonconstant_terms=sum(bool(s) for s in poly),
               width=width, estimated_additions=additions, width_limit=WIDTH_LIMIT, additions_limit=ADD_LIMIT,
               virtual_memory_limit_MiB=768, compile_and_order_s=compile_s,
               elimination_order=[v for v, _, _ in steps])
    if width > WIDTH_LIMIT or additions > ADD_LIMIT:
        out.update(status="unsolved_budget")
    else:
        t = perf_counter()
        lo, mask_lo = optimize(poly, steps, False)
        hi, mask_hi = optimize(poly, steps, True)
        assert recount(row, mask_lo) == lo and recount(row, mask_hi) == hi
        out.update(status="solved", lo=lo, hi=hi, mask_lo=mask_lo, mask_hi=mask_hi,
                   witness_recount=True, solve_and_recount_s=perf_counter()-t)
        if known:
            assert [lo, hi] == [known["lo"], known["hi"]]
            out["exact_grid_match"] = True
    out["process_high_water_RSS_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out


def main():
    parser = argparse.ArgumentParser()
    for name in ("inputs", "primary", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    inputs = list(map(json.loads, args.inputs.read_text().splitlines()))
    known = {r["id"]: r for r in map(json.loads, args.primary.read_text().splitlines())}
    rows = list(inputs)
    for row in inputs:
        if not row["id"].endswith("/random/107/12"):
            continue
        n = row["n"]
        perm = list(range(n))
        random.Random(107).shuffle(perm)
        pairs = [list(p) for p in zip(perm[::2], perm[1::2])]
        assert pairs[:12] == row["pairs"]
        for m in sorted({min(18,n//2), min(24,n//2), n//2}):
            rows.append(dict(row, id=row["id"].rsplit("/", 1)[0]+"/"+str(m), pairs=pairs[:m]))
    with args.output.open("w") as f:
        for row in rows:
            outcome = evaluate(row, known.get(row["id"]))
            outcome["cohort"] = "primary" if row["id"] in known else "follow_up"
            f.write(json.dumps(outcome) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
