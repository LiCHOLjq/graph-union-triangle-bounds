"""Exact endpoints by exhaustive quadratic screening and sparse cubic corrections."""
import argparse
import json
from itertools import combinations
from pathlib import Path

from solve import compile_factors, coefficients, recount, transform


def check(row, expected):
    k = len(row["pairs"])
    factors, _ = compile_factors(row)
    coeffs = coefficients(factors, k, 0)
    projected = [8 * c for c in coeffs]
    cubics = [(m, c) for m, c in enumerate(coeffs) if c and m.bit_count() == 3]
    radius = sum(abs(c) for m, c in cubics)
    # Subtract c*(2*x_i-1)*(2*x_j-1)*(2*x_l-1) before evaluating any world.
    for mask, c in cubics:
        bits = [1 << i for i in range(k) if (1 << i) & mask]
        projected[mask] = 0
        projected[0] += c
        for bit in bits:
            projected[bit] -= 2 * c
        for i, j in combinations(bits, 2):
            projected[i | j] += 4 * c
    transform(projected)

    def exact(x):
        residual = sum(c if (m & x).bit_count() % 2 else -c for m, c in cubics)
        scaled = projected[x] + residual
        if scaled % 8:
            raise ValueError("Noninteger reconstructed count.")
        return scaled // 8

    low_seed = projected.index(min(projected))
    high_seed = projected.index(max(projected))
    checked = {x: exact(x) for x in {low_seed, high_seed}}
    low, high = checked[low_seed], checked[high_seed]
    for x, q8 in enumerate(projected):
        if x not in checked and (q8 - radius < 8 * low or q8 + radius > 8 * high):
            checked[x] = exact(x)
    lo_mask = min(checked, key=checked.get)
    hi_mask = max(checked, key=checked.get)
    endpoints = [checked[lo_mask], checked[hi_mask]]
    if endpoints != expected or endpoints != [recount(row, lo_mask), recount(row, hi_mask)]:
        raise ValueError(("Endpoint verification failed", row["id"], endpoints, expected))
    return dict(id=row["id"], lo=endpoints[0], hi=endpoints[1], lo_mask=lo_mask,
                hi_mask=hi_mask, low_seed=low_seed, high_seed=high_seed,
                seed_counts=[low, high], radius_times_eight=radius,
                cubic_terms=len(cubics), checked_worlds=len(checked),
                seed_worlds=len({low_seed, high_seed}), quadratic_worlds=len(projected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("instances", "reference", "reductions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    refs = {r["id"]: [r["lo"], r["hi"]] for r in
            (json.loads(l) for l in args.reference.read_text().splitlines())}
    with args.instances.open() as source, args.output.open("w") as out:
        for line in source:
            row = json.loads(line)
            print(json.dumps(check(row, refs[row["id"]])), file=out)
        witness = json.loads(args.reductions.read_text())["quadratic_witness"]
        row = {**witness, "id": "synthetic/walsh-counterexample", "n": 8}
        print(json.dumps(check(row, [min(witness["truth"]), max(witness["truth"])])), file=out)


if __name__ == "__main__":
    main()
