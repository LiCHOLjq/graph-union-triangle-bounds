"""Uniform-world least-squares quadratic projection; post hoc diagnostic."""
import argparse
import json
import math
from pathlib import Path

from solve import compile_factors, coefficients, transform


def hadamard(values):
    step = 1
    while step < len(values):
        for start in range(0, len(values), step * 2):
            for i in range(start, start + step):
                x, y = values[i], values[i + step]
                values[i] = x + y
                values[i + step] = x - y
        step *= 2


def endpoint(truth, prediction, opt, sign):
    target = opt(truth)
    projected = opt(prediction)
    selected = [v for v, w in zip(truth, prediction) if w == projected]
    regret = [sign * (v - target) for v in selected]
    return dict(truth=target, projected_numerator=projected, chosen=len(selected),
                optimal_choices=sum(v == target for v in selected),
                best_regret=min(regret), worst_regret=max(regret))


def diagnose(row):
    k = len(row["pairs"])
    n = 1 << k
    factors, _ = compile_factors(row)
    monomials = coefficients(factors, k, 0)
    truth = monomials.copy()
    transform(truth)
    scaled_spectrum = truth.copy()
    hadamard(scaled_spectrum)
    for i, value in enumerate(scaled_spectrum):
        if i.bit_count() > 3 and value:
            raise ValueError("Objective exceeded degree three.")
    approximation = [v if i.bit_count() <= 2 else 0 for i, v in enumerate(scaled_spectrum)]
    hadamard(approximation)
    residual = [v * n - w for v, w in zip(truth, approximation)]
    sse = sum(r * r for r in residual)
    # Parseval plus x_i = (1 - chi_i)/2 give MSE=sum(cubic_coeff^2)/64.
    cubic_squares = sum(v * v for i, v in enumerate(monomials) if i.bit_count() == 3)
    if 64 * sse != cubic_squares * n**3:
        raise ValueError("Spectral and monomial residuals disagree.")
    return dict(id=row["id"], denominator=n, squared_error_numerator=sse,
                squared_error_denominator=n**3, rmse=math.sqrt(sse / n**3),
                max_absolute_error_numerator=max(map(abs, residual)),
                incorrect_worlds=sum(r != 0 for r in residual),
                min=endpoint(truth, approximation, min, 1),
                max=endpoint(truth, approximation, max, -1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instances", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.instances.open() as source, args.output.open("w") as out:
        for line in source:
            print(json.dumps(diagnose(json.loads(line))), file=out)


if __name__ == "__main__":
    main()
