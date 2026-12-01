"""Check deterministic scientific outputs from the follow-up experiments."""
import csv
import json
from pathlib import Path
import sys

original, replay = (Path(arg)/"experiments" for arg in sys.argv[1:])
def read(directory, name):
    path=directory/name
    if path.suffix==".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if path.suffix==".csv":
        with path.open(encoding="utf8",newline="") as handle:
            return list(csv.DictReader(handle))
    return json.loads(path.read_text(encoding="utf8"))

for name in ("attribute_blocks.json","solver_control_oracle.jsonl","search_curve.csv","search_instances.csv","search_trials.csv","search_width_strata.csv"):
    if read(original,name)!=read(replay,name):
        raise ValueError("Reproduction mismatch: "+name)

name="screening_scale_results.json"
a,b=read(original,name),read(replay,name)
def scientific(row):
    return (row["id"],row["projection"],{k:(v["endpoints"],v["masks"],v["reconstructed"]) for k,v in row["methods"].items()})
for field in ("primary","extensions"):
    if [r["id"] for r in a[field]]!=[r["id"] for r in b[field]]:
        raise ValueError("Screening/scale instance mismatch")
if [scientific(r) for r in a["primary"]+[a["counterexample"]]] != [scientific(r) for r in b["primary"]+[b["counterexample"]]]:
    raise ValueError("Projection or reconstruction mismatch")
for x,y in zip(a["extensions"],b["extensions"]):
    for k in ("active","active_component_sizes","nonconstant_terms","terms_by_degree"):
        if x[k]!=y[k]:
            raise ValueError("Elimination structure mismatch")
    for order,left in x["orders"].items():
        right=y["orders"][order]
        for k in ("width","order","estimated_additions","accepted","endpoints","masks"):
            if left.get(k)!=right.get(k):
                raise ValueError("Elimination order or endpoint mismatch")

name="solver_results.jsonl"
old={r["id"]:r for r in read(original,name)}
new={r["id"]:r for r in read(replay,name)}
if set(old)!=set(new):
    raise ValueError("LP/MILP case mismatch")
for key,r in old.items():
    for side in ("min","max"):
        left,right=r["lp"][side],new[key]["lp"][side]
        if left.get("safe_bound")!=right.get("safe_bound"):
            raise ValueError("LP bound mismatch: "+key)
        lm,rm=r["milp"][side],new[key]["milp"][side]
        if lm["status"]!=0 or rm["status"]!=0:
            raise ValueError("MILP endpoint was not proved optimal: "+key+" "+side)
        if lm["witness"]!=rm["witness"]:
            raise ValueError("Optimal MILP value mismatch: "+key)
print("Verified follow-up design, search trajectories, projection, elimination results, control oracle, LP bounds and all 160 optimal MILP endpoints.")
