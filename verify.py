"""Check all distributed files and optionally compare the primary solver replay."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RUNTIME={"compile_seconds","transform_and_summary_seconds","seconds","compile_and_order_s","solve_and_recount_s","process_high_water_RSS_KiB"}

def stable(value):
    if isinstance(value,dict):
        return {k:stable(v) for k,v in value.items() if k not in RUNTIME}
    if isinstance(value,list):
        return [stable(v) for v in value]
    return value

def read(path):
    if path.suffix==".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    return json.loads(path.read_text(encoding="utf8"))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary",type=Path)
    args=parser.parse_args()
    seen=set()
    for line in (ROOT/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest,rel=line.split("  ",1)
        path=(ROOT/rel).resolve()
        if rel in seen or ROOT not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("Invalid release file: "+rel)
        seen.add(rel)
    print(f"Verified SHA-256 for {len(seen)} distributed files.")
    if args.primary:
        names=("results.jsonl","frontier_results.jsonl","walsh_results.jsonl","scale_results.jsonl","projection_screen.jsonl","reductions.json","oracle_results.json")
        for name in names:
            actual=read(args.primary/name)
            reference=read(ROOT/"artifact"/"recorded"/name)
            if name=="oracle_results.json":
                for key in ("python","platform"):
                    actual.pop(key)
                    reference.pop(key)
            if stable(actual)!=stable(reference):
                raise ValueError("Deterministic result mismatch: "+name)
        print("Reproduced all seven primary result files.")

if __name__=="__main__":
    main()
