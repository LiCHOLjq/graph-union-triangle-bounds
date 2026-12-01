"""Independent C++17 rebuild-and-count endpoints and budget-matched search."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def check_edges(n, edges):
    normalized = sorted(tuple(sorted(e)) for e in edges)
    if len(normalized) != len(set(normalized)) or any(
        not 0 <= u < v < n for u, v in normalized
    ):
        raise ValueError("Input layers must be simple, loop-free graphs.")
    return normalized


def decode(line):
    lo, hi, lw, hw, calls, seconds = line.split()
    return dict(lo=int(lo), hi=int(hi), lo_mask=int(lw), hi_mask=int(hw),
                unique_calls=int(calls), seconds=float(seconds))


def verify_witness(n, a, b, pairs, state):
    perm = list(range(n))
    for i, (x, y) in enumerate(pairs):
        if state >> i & 1:
            perm[x], perm[y] = perm[y], perm[x]
    upper = [set() for _ in range(n)]
    for x, y in a:
        upper[x].add(y)
    for x, y in b:
        i, j = sorted([perm[x], perm[y]])
        upper[i].add(j)
    return sum(len(row & upper[j]) for row in upper for j in row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instances", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    exact_keys = set()
    cpp = Path(__file__).with_name("frontier_kernel.cpp")
    with tempfile.TemporaryDirectory() as tmp, args.output.open("w") as out:
        exe = str(Path(tmp, "counter"))
        subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", str(cpp), "-o", exe],
                       check=True)
        for line in args.instances.read_text().splitlines():
            case = json.loads(line)
            n, name, pairs = case["n"], case["id"], case["pairs"]
            a, b = (check_edges(n, case[k]) for k in ("a", "b"))
            vertices = [v for e in pairs for v in e]
            if len(vertices) != len(set(vertices)) or any(not 0 <= v < n for v in vertices):
                raise ValueError("Ambiguity blocks must be disjoint pairs.")
            key = name.split("/")[0], len(pairs)
            exact = key not in exact_keys and len(pairs) in (8, 12)
            exact_keys.add(key)
            seed = int.from_bytes(hashlib.sha256(("frontier-v1|" + name).encode()).digest()[:8], "big")
            header = f"{n} {len(a)} {len(b)} {len(pairs)} {int(exact)} {seed}"
            edges_text = "\n".join(f"{u} {v}" for u, v in a + b + pairs)
            run = subprocess.run([exe], input=header + "\n" + edges_text + "\n",
                                 capture_output=True, check=True, text=True)
            labels = ["hill", "uniform"] + (["exhaustive"] if exact else [])
            lines = run.stdout.strip().splitlines()
            if len(lines) != len(labels):
                raise RuntimeError("Incomplete kernel output.")
            results = {k: decode(v) for k, v in zip(labels, lines)}
            if results["hill"]["unique_calls"] != results["uniform"]["unique_calls"]:
                raise RuntimeError("Mismatched search budgets.")
            audited = {}
            for res in results.values():
                for endpoint in ("lo", "hi"):
                    state = res[endpoint + "_mask"]
                    if state not in audited:
                        audited[state] = verify_witness(n, a, b, pairs, state)
                    if audited[state] != res[endpoint]:
                        raise ValueError(f"Witness mismatch for {name}.")
            record = dict(id=name, seed=seed, witness_replay_count=len(audited), **results)
            print(json.dumps(record, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
