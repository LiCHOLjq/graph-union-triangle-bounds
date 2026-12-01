"""Compare two optimization models and verify integer endpoint certificates.

Run from any directory: python -B lp_milp.py --output solver_results.jsonl
Replay saved LP bounds and graph witnesses: add --verify-only to the same command.
"""

import argparse
import gzip
import json
import math
import platform
import random
import sys
import warnings
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, OptimizeWarning, linprog, milp
from scipy.sparse import coo_matrix

ARTIFACT = Path(__file__).resolve().parents[1] / "artifact"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ARTIFACT / "code"))
from solve import compile_factors

DENOMINATOR = 1_000_000


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def recount(row, mask):
    """Rebuild the simple graph, count each triangle once at its lowest two vertices."""
    permutation = list(range(row["n"]))
    for k, (i, j) in enumerate(row["pairs"]):
        if mask >> k & 1:
            permutation[i], permutation[j] = permutation[j], permutation[i]
    upper = [set() for _ in permutation]
    for i, j in row["a"]:
        upper[min(i,j)].add(max(i,j))
    for i, j in row["b"]:
        u, v = sorted((permutation[i], permutation[j]))
        upper[u].add(v)
    return sum(len(upper[u] & upper[v]) for u, neighbors in enumerate(upper) for v in neighbors)


def cut_instance(name, m, edges):
    graph_a, graph_b = [], []
    for e, (i,j) in enumerate(sorted(tuple(sorted(pair)) for pair in edges)):
        u, v = 2*m+2*e, 2*m+2*e+1
        graph_a.extend([(2*i,u), (2*j,u), (2*i+1,v), (2*j+1,v)])
        graph_b.append((2*i,2*j+1))
    return dict(id="cut/"+name, n=2*m+2*len(edges), a=graph_a, b=graph_b,
                pairs=[(2*i,2*i+1) for i in range(m)])


def cycle_edges(n, start=0):
    return [(start+i,start+(i+1)%n) for i in range(n)]


def cases():
    primary = read_jsonl(ARTIFACT / "data/instances.jsonl")
    references = {r["id"]:[r["lo"],r["hi"]] for r in read_jsonl(ARTIFACT / "recorded/results.jsonl")}
    by_network = {r["id"].split("/")[0]:r for r in primary}
    for row in primary:
        yield "primary",row,references[row["id"]]
    for ext in read_jsonl(ARTIFACT / "recorded/scale_results.jsonl"):
        if ext["cohort"] == "follow_up":
            row = dict(by_network[ext["id"].split("/")[0]],id=ext["id"],pairs=ext["pairs"])
            yield "extension",row,([ext["lo"],ext["hi"]] if ext["status"]=="solved" else None)
    for n in [5,9]:
        yield "control",cut_instance(f"cycle-{n}",n,cycle_edges(n)),[0,n-1]
    disjoint = [e for i in range(3) for e in cycle_edges(5,5*i)]
    yield "control",cut_instance("three-cycles-5",15,disjoint),[0,12]
    yield "control",cut_instance("complete-9",9,list(combinations(range(9),2))),[0,20]
    for seed in [20261101,20261102]:
        rng = random.Random(seed)
        edges = [e for e in combinations(range(24),2) if rng.random() < 0.25]
        yield "control",cut_instance(f"gnp-24-025-{seed}",24,edges),None


class Matrix:
    """Sparse integer matrix and right-hand side, assembled one row at a time."""
    def __init__(self):
        self.row, self.col, self.value, self.rhs = [], [], [], []

    def add(self, indices, weights, rhs):
        self.row.extend([len(self.rhs)] * len(indices))
        self.col.extend(indices)
        self.value.extend(weights)
        self.rhs.append(rhs)

    def arrays(self, columns):
        matrix = coo_matrix((self.value,(self.row,self.col)),shape=(len(self.rhs),columns),
                            dtype=np.int64).tocsr()
        return matrix,np.asarray(self.rhs,dtype=np.int64)


def build_lp(groups):
    costs, starts, marginal = [], [], {}
    eq = Matrix()
    for scope, table in groups:
        start = len(costs)
        starts.append(start)
        costs.extend(table)
        local = list(range(start,len(costs)))
        eq.add(local,[1]*len(local),1)
        # Equality of all singleton and pair moments matches the full marginal
        # on every overlap, since two distinct scopes share at most two bits.
        for size in range(1,min(2,len(scope))+1):
            for positions in combinations(range(len(scope)),size):
                subset = tuple(scope[i] for i in positions)
                mask = sum(1<<i for i in positions)
                event = [j for j in local if ((j-start)&mask)==mask]
                if subset in marginal:
                    first = marginal[subset]
                    eq.add(event+first,[1]*len(event)+[-1]*len(first),0)
                else:
                    marginal[subset] = event
    A,b = eq.arrays(len(costs))
    return A,b,np.asarray(costs,dtype=np.int64),marginal,starts


def build_milp(groups, bits, constant):
    # Independently expand the local tables using inclusion-exclusion. Each
    # product of degree 2 or 3 has a continuous AND variable and binary inputs.
    coefficients = Counter({():constant})
    for scope, table in groups:
        for mask in range(len(table)):
            subset = mask
            total = 0
            while True:
                sign = -1 if (mask^subset).bit_count()%2 else 1
                total += sign*table[subset]
                if subset==0:
                    break
                subset = (subset-1)&mask
            term = tuple(v for j,v in enumerate(scope) if mask>>j&1)
            coefficients[term] += total
    costs = [coefficients[(j,)] for j in range(bits)]
    con = Matrix()
    for term, value in sorted(coefficients.items()):
        if len(term)<2 or value==0:
            continue
        z = len(costs)
        costs.append(value)
        for v in term:
            con.add([z,v],[1,-1],0)
        con.add([*term,z],[1]*len(term)+[-1],len(term)-1)
    A,b = con.arrays(len(costs))
    return A,b,np.asarray(costs,dtype=np.int64),coefficients[()]


def safe_bound(lp, sign, constant, y):
    """Verified integral bound, valid for ANY rational equality multipliers y/D."""
    A,b,c,_,starts = lp
    # Guard the sparse int64 product. The final sum uses Python integers.
    size_bound = int(max(abs(y),default=0))*A.nnz + DENOMINATOR*int(max(abs(c),default=0))
    if size_bound >= 2**62:
        raise ArithmeticError("Integer verification needs a larger accumulator")
    r = DENOMINATOR*sign*c-A.T@y
    bound = sum(int(bj)*int(yj) for bj,yj in zip(b,y)) + sign*DENOMINATOR*constant
    for start,end in zip(starts,starts[1:]+[len(c)]):
        # The local state weights are nonnegative and sum to one.
        bound += int(min(r[start:end]))
    # Every genuine alignment has an integer score; apply ceiling to the lower bound.
    return sign*(-((-bound)//DENOMINATOR))


def solve_lp(row, lp, constant, sign, options):
    A,b,c,first,_ = lp
    start = perf_counter()
    sol = linprog(sign*c, A_eq=A, b_eq=b, bounds=(0,1), method="highs", options=options)
    seconds = perf_counter()-start
    out = dict(status=int(sol.status),message=sol.message,solve_s=seconds)
    if not sol.success:
        return out,[]
    start = perf_counter()
    y = np.rint(DENOMINATOR*sol.eqlin.marginals).astype(np.int64)
    marg = [sum(sol.x[first[(v,)]]) if (v,) in first else 0 for v in range(len(row["pairs"]))]
    mask = sum(1<<i for i,p in enumerate(marg) if p>0.5)
    feasible = recount(row,mask)
    bound = safe_bound(lp,sign,constant,y)
    gap = sign*(feasible-bound)
    assert gap>=0
    out.update(objective=float(constant+sign*sol.fun),safe_bound=bound,mask=str(mask),
               witness=feasible,fractional_bits=sum(1 for p in marg if 1e-7<p<1-1e-7),
               witness_gap=gap,certified=(gap==0),verify_s=perf_counter()-start)
    sparse_y = [[int(i),int(y[i])] for i in np.flatnonzero(y)]
    return out,sparse_y


def solve_milp(row, model, sign, options):
    A,b,c,constant = model
    bits = len(row["pairs"])
    integ = np.zeros(len(c),dtype=int)
    integ[:bits] = 1
    start = perf_counter()
    res = milp(sign*c,integrality=integ,bounds=Bounds(0,1),
               constraints=LinearConstraint(A,-np.inf,b),
               options={**options,"mip_rel_gap":0.0})
    seconds = perf_counter()-start
    out = dict(status=int(res.status),message=res.message,solve_s=seconds)
    if res.x is not None:
        mask = sum(1<<i for i,x in enumerate(res.x[:bits]) if x>0.5)
        observed = recount(row,mask)
        assert abs(observed-(constant+sign*res.fun))<1e-5
        out.update(mask=str(mask),witness=observed,objective=float(constant+sign*res.fun))
    dual = getattr(res,"mip_dual_bound",None)
    if dual is not None and math.isfinite(dual):
        out["solver_bound"] = float(constant+sign*dual)
        if res.x is not None:
            out["absolute_gap"] = max(0.0,sign*(out["witness"]-out["solver_bound"]))
    gap, nodes = getattr(res,"mip_gap",None),getattr(res,"mip_node_count",None)
    if gap is not None and math.isfinite(gap):
        out["native_relative_gap"] = float(gap)
    if nodes is not None:
        out["nodes"] = int(nodes)
    return out


def compile_tables(row):
    tables,_ = compile_factors(row)
    # Keep nominal scopes even if their complete objective table is zero.
    return sorted((s,t[0]) for s,t in tables.items() if s),tables.get((),([0],))[0][0]


def run(cohort, row, reference, options):
    t0 = perf_counter()
    groups,constant = compile_tables(row)
    t1 = perf_counter()
    lp = build_lp(groups)
    t2 = perf_counter()
    model = build_milp(groups,len(row["pairs"]),constant)
    t3 = perf_counter()
    report = dict(id=row["id"],cohort=cohort,pairs=len(row["pairs"]),vertices=row["n"],
                  scopes=len(groups),zero_tables=sum(not any(t) for _,t in groups),
                  reference=reference,compile_s=t1-t0,lp_build_s=t2-t1,milp_build_s=t3-t2,
                  lp_variables=len(lp[2]),lp_equalities=len(lp[1]),milp_variables=len(model[2]),
                  milp_inequalities=len(model[1]),time_limit_per_direction_s=options["time_limit"],
                  lp={},milp={})
    proof = dict(id=row["id"],denominator=DENOMINATOR)
    for i,(side,sign) in enumerate([("min",1),("max",-1)]):
        value,y = solve_lp(row,lp,constant,sign,options)
        integer = solve_milp(row,model,sign,options)
        report["lp"][side],report["milp"][side],proof[side] = value,integer,y
        if reference and integer["status"]==0:
            assert integer["witness"]==reference[i]
        if value.get("certified") and integer["status"]==0:
            assert value["witness"]==integer["witness"]
        if reference and "safe_bound" in value:
            assert sign*(reference[i]-value["safe_bound"])>=0
    return report,proof


def replay_bound(groups, constant, sign, proof):
    """Check the proof in Python integers, independently of SciPy's LP matrix."""
    multipliers = dict(proof)
    pointer = 0
    total = DENOMINATOR*sign*constant
    reduced = [[sign*DENOMINATOR*v for v in table] for _,table in groups]
    representatives = {}
    for g,(scope,table) in enumerate(groups):
        # Normalization equality in this scope.
        y = multipliers.get(pointer,0)
        pointer += 1
        total += y
        reduced[g] = [v-y for v in reduced[g]]
        for size in range(1,min(len(scope),2)+1):
            for key in combinations(scope,size):
                selected = [j for j in range(len(table))
                            if all(j>>scope.index(bit)&1 for bit in key)]
                if key not in representatives:
                    representatives[key] = (g,selected)
                    continue
                y = multipliers.get(pointer,0)
                pointer += 1
                if y:
                    old,indices = representatives[key]
                    for j in selected:
                        reduced[g][j] -= y
                    for j in indices:
                        reduced[old][j] += y
    assert len(multipliers)==len(proof) and all(0<=i<pointer for i in multipliers)
    total += sum(min(table) for table in reduced)
    return sign*(-((-total)//DENOMINATOR))


def verify(results_path, certs_path):
    records = {r["id"]:r for r in read_jsonl(results_path)}
    with gzip.open(certs_path,"rt",encoding="utf-8") as source:
        certificates = {r["id"]:r for r in map(json.loads,source)}
    assert records.keys()==certificates.keys()
    checked = set()
    for _,row,_ in cases():
        if row["id"] not in records:
            continue
        outcome,proof = records[row["id"]],certificates[row["id"]]
        groups,constant = compile_tables(row)
        assert proof["denominator"]==DENOMINATOR
        for side,sign in [("min",1),("max",-1)]:
            value = outcome["lp"][side]
            if "safe_bound" in value:
                bound = replay_bound(groups,constant,sign,proof[side])
                count = recount(row,int(value["mask"]))
                assert count==value["witness"] and bound==value["safe_bound"]
                assert sign*(count-bound)==value["witness_gap"]
            integer = outcome["milp"][side]
            if "witness" in integer:
                assert recount(row,int(integer["mask"]))==integer["witness"]
        checked.add(row["id"])
    assert checked==records.keys()
    print(f"Verified {len(checked)} records, saved rational LP bounds and all available witness masks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("solver_results.jsonl"))
    parser.add_argument("--time-limit",type=float,default=120)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--case",help="Only include identifiers containing this substring")
    args = parser.parse_args()
    certificates = args.output.with_name(args.output.stem+"_certificates.jsonl.gz")
    if args.verify_only:
        verify(args.output,certificates)
        return
    args.output.parent.mkdir(exist_ok=True,parents=True)
    # SciPy forwards the HiGHS threads option and warns about its adapter-level name.
    warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=OptimizeWarning)
    warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
    options = {"time_limit":args.time_limit,"threads":1}
    environment = dict(python=platform.python_version(),system=platform.platform(),
                       processor=platform.processor(),scipy=scipy.__version__,numpy=np.__version__,
                       threads=1,time_limit_s=args.time_limit,
                       timing="One wall-clock run per direction, LP then MILP. Shared compile_s excludes model builds.")
    args.output.with_name(args.output.stem+"_environment.json").write_text(
        json.dumps(environment,indent=2)+"\n",encoding="utf-8")
    with args.output.open("w",encoding="utf-8") as dest,gzip.open(certificates,"wt",encoding="utf-8") as proof:
        for cohort,row,ref in cases():
            if args.case and args.case not in row["id"]:
                continue
            data,certificate = run(cohort,row,ref,options)
            print(json.dumps(data),file=dest,flush=True)
            print(json.dumps(certificate,separators=(",",":")),file=proof)
            print(row["id"],flush=True)
    verify(args.output,certificates)


if __name__=="__main__":
    main()
