"""Reproduce endpoint-only timing, integer screening and elimination-order sensitivity.

Run from any directory with Python 3.10+, NumPy and Matplotlib. No files in the
sealed artifact are written. Time and tracemalloc runs are separate. A stage's
memory is its additional peak over live traced allocations at stage entry.
Method peaks are relative to entry with an already compiled objective.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter_ns
import tracemalloc

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifact"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ART / "code"))
from solve import recount, transform, triangles

METHODS = ("direct", "original", "integer")
ORDERS = ("min_fill", "min_degree")


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


class Meter:
    def __init__(self, memory=False):
        self.memory = memory
        self.ms = {}
        self.peak = {}
        self.total_peak = 0

    def stage(self, name, function, *args):
        if self.memory:
            live = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
        start = perf_counter_ns()
        value = function(*args)
        self.ms[name] = (perf_counter_ns() - start) / 1e6
        if self.memory:
            peak = tracemalloc.get_traced_memory()[1]
            self.peak[name] = peak - live
            self.total_peak = max(self.total_peak, peak)
        return value


def measure(function, *args, memory=False):
    meter = Meter(memory)
    if memory:
        tracemalloc.start()
    try:
        start = perf_counter_ns()
        result = function(meter, *args)
        total = (perf_counter_ns() - start) / 1e6
    finally:
        if memory:
            tracemalloc.stop()
    if memory:
        return result, {"stage_extra_peak_bytes": meter.peak, "peak_bytes": meter.total_peak}
    return result, {**meter.ms, "total": total}


def make_support(row):
    n = row["n"]
    left, right = ({tuple(edge) for edge in row[key]} for key in ("a", "b"))
    owner, mate = [-1] * n, list(range(n))
    for bit, (u, v) in enumerate(row["pairs"]):
        owner[u] = owner[v] = bit
        mate[u], mate[v] = v, u
    adj = [set() for _ in range(n)]
    for u, v in left:
        adj[u].add(v)
        adj[v].add(u)
    for u, v in right:
        for a in {u, mate[u]}:
            for b in {v, mate[v]}:
                if a != b:
                    adj[a].add(b)
                    adj[b].add(a)
    return left, right, owner, mate, adj


def compile_tables(graph):
    left, right, owner, mate, adj = graph
    scopes = {}
    n_tri = 0
    for tri in triangles(adj):
        n_tri += 1
        scope = tuple(sorted({owner[v] for v in tri if owner[v] >= 0}))
        table = scopes.setdefault(scope, [0] * (1 << len(scope)))
        triggers = [(1 << scope.index(owner[v])) if owner[v] >= 0 else 0 for v in tri]
        required = [(i, j) for i, j in ((0, 1), (0, 2), (1, 2)) if (tri[i], tri[j]) not in left]
        for mask in range(len(table)):
            pre = [mate[v] if mask & bit else v for v, bit in zip(tri, triggers)]
            if all((min(pre[i], pre[j]), max(pre[i], pre[j])) in right for i, j in required):
                table[mask] += 1
    return scopes, n_tri


def aggregate(scopes):
    coeff = Counter()
    for scope, table in scopes.items():
        local = table.copy()
        transform(local, inverse=True)
        for mask, value in enumerate(local):
            if value:
                term = tuple(v for j, v in enumerate(scope) if mask >> j & 1)
                coeff[term] += value
    return {s: c for s, c in coeff.items() if c}


def compile_objective(meter, row, dense):
    graph = meter.stage("support", make_support, row)
    tables, n_tri = meter.stage("triangles_and_tables", compile_tables, graph)
    coeff = meter.stage("aggregate", aggregate, tables)
    stats = {"support_edges": sum(map(len, graph[-1])) // 2, "support_triangles": n_tri,
             "scope_tables": len(tables)}
    if dense:
        def as_vector():
            vector = [0] * (1 << len(row["pairs"]))
            for s, c in coeff.items():
                vector[sum(1 << i for i in s)] = c
            return vector
        coeff = meter.stage("dense_conversion", as_vector)
    return coeff, stats


def projection(coeff):
    q = [8 * c for c in coeff]
    cubics = []
    for mask, c in enumerate(coeff):
        if c and mask.bit_count() == 3:
            bits = [1 << i for i in range(mask.bit_length()) if mask >> i & 1]
            cubics.append((mask, c))
            q[mask] = 0
            q[0] += c
            for bit in bits:
                q[bit] -= 2 * c
            for a, b in combinations(bits, 2):
                q[a | b] += 4 * c
    return q, cubics, sum(abs(c) for _, c in cubics)


def extreme_masks(vals):
    return vals.index(min(vals)), vals.index(max(vals))


def reconstruct(q8, cubics, x):
    residual = sum(c if (x & mask).bit_count() % 2 else -c for mask, c in cubics)
    count, remainder = divmod(q8[x] + residual, 8)
    if remainder:
        raise ValueError("Reconstructed count is fractional")
    return count


def endpoint_method(meter, method, coeff):
    if method == "direct":
        vals = meter.stage("prepare", list, coeff)
        meter.stage("transform", transform, vals)
        lo, hi = meter.stage("find_extrema", extreme_masks, vals)
        return [vals[lo], vals[hi]], [lo, hi], None
    q, cubics, radius = meter.stage("prepare", projection, coeff)
    meter.stage("transform", transform, q)
    lo, hi = meter.stage("find_extrema", extreme_masks, q)
    seeds = meter.stage("evaluate_seeds", lambda: {x: reconstruct(q, cubics, x) for x in {lo, hi}})
    low, high = seeds[lo], seeds[hi]
    def candidates():
        # Counts use eighth-triangle units. Strict improvement of an integer
        # requires at least one full triangle beyond an incumbent.
        if method == "integer":
            lower, upper = 8*(low-1), 8*(high+1)
            return [x for x,v in enumerate(q) if x not in seeds and
                    (v-radius <= lower or v+radius >= upper)]
        lower, upper = 8*low, 8*high
        return [x for x,v in enumerate(q) if x not in seeds and
                (v-radius < lower or v+radius > upper)]
    pending = meter.stage("screen", candidates)
    def complete():
        for x in pending:
            seeds[x] = reconstruct(q, cubics, x)
        lo_mask, hi_mask = min(seeds, key=seeds.get), max(seeds, key=seeds.get)
        return [seeds[lo_mask], seeds[hi_mask]], [lo_mask, hi_mask], len(seeds)
    return meter.stage("finish", complete)


def diagnostics(c):
    t = c.copy()
    transform(t)
    q, cubics, r = projection(c)
    transform(q)
    residuals = [8*v-w for v,w in zip(t,q)]
    result = {"radius": r/8, "cubic_terms": len(cubics), "max_abs_residual": max(map(abs,residuals))/8}
    for side, op, sign in (("min",min,1),("max",max,-1)):
        target, predicted = op(t), op(q)
        at = [i for i,v in enumerate(q) if v == predicted]
        next_level = [sign*(v-predicted)/8 for v in q if v != predicted]
        result[side] = {"q_ties": len(at), "true_ties": t.count(target),
                        "worst_projected_regret": max(sign*(t[i]-target) for i in at),
                        "gap_to_next_distinct_q": min(next_level, default=None),
                        "residual_range_at_q_extrema": [opx(residuals[i] for i in at)/8 for opx in (min,max)]}
    return result


def profile_compilation(row, dense):
    (c, stats), time = measure(compile_objective, row, dense)
    _, mem = measure(compile_objective, row, dense, memory=True)
    return c, {**stats, "ms": time, **mem}


def benchmark(row, reference, original, repeat, index):
    coeff, comp = profile_compilation(row, True)
    measurements = {method: [] for method in METHODS}
    methods = {}
    for method in METHODS:
        (bounds, masks, count), mem = measure(endpoint_method, method, coeff, memory=True)
        if bounds != reference or bounds != [recount(row, x) for x in masks]:
            raise ValueError((row["id"], method, bounds, reference))
        if method == "original" and count != original["checked_worlds"]:
            raise ValueError(("Original-screen discrepancy",row["id"]))
        methods[method] = {"endpoints": bounds, "masks": masks, "reconstructed": count, **mem}
    for rep in range(repeat):
        shift = (rep + index) % len(METHODS)
        for method in METHODS[shift:]+METHODS[:shift]:
            answer, timing = measure(endpoint_method, method, coeff)
            if answer[0] != reference:
                raise ValueError((row["id"], method))
            measurements[method].append(timing)
    for method in METHODS:
        trials = measurements[method]
        methods[method]["ms"] = {k: statistics.median(t[k] for t in trials) for k in trials[0]}
        methods[method]["trial_totals_ms"] = [t["total"] for t in trials]
    return {"id": row["id"], "pairs": len(row["pairs"]), "compile": comp,
            "methods": methods, "projection": diagnostics(coeff)}


def interaction(coeff, m):
    graph = {v: set() for v in range(m)}
    active = set()
    for s in coeff:
        active.update(s)
        for v in s:
            graph[v].update(set(s)-{v})
    sizes = []
    unseen = active.copy()
    while unseen:
        stack = [unseen.pop()]
        size = 0
        while stack:
            v = stack.pop()
            size += 1
            new = graph[v] & unseen
            unseen.difference_update(new)
            stack.extend(new)
        sizes.append(size)
    return graph, {"active": len(active), "active_component_sizes": sorted(sizes, reverse=True),
                   "nonconstant_terms": sum(bool(s) for s in coeff),
                   "terms_by_degree": dict(Counter(map(len,coeff)))}


def schedule(initial, coeff, method):
    graph = {i: set(neighbors) for i,neighbors in initial.items()}
    factors = [set(s) for s in coeff if s]
    steps = []
    while graph:
        def priority(v):
            neighbors = graph[v]
            if method == "min_degree":
                return len(neighbors), v
            missing = sum(len(neighbors - graph[w]) - 1 for w in neighbors)//2
            return missing, len(neighbors), v
        v = min(graph, key=priority)
        ns = tuple(sorted(graph.pop(v)))
        n_factors = sum(v in f for f in factors)
        factors = [f for f in factors if v not in f]
        if ns:
            factors.append(set(ns))
        for w in ns:
            graph[w].discard(v)
            graph[w].update(set(ns)-{w})
        steps.append((v, ns, n_factors))
    return steps


def optimize(coeff, steps, maximum):
    # Dense broadcasting and deterministic tie breaking match artifact/code/scale.py.
    factors = []
    constant = coeff.get((), 0)
    for scope, weight in coeff.items():
        if scope:
            table = np.zeros((2,)*len(scope), dtype=np.int64)
            table[(1,)*len(scope)] = weight
            factors.append((scope,table))
    back = []
    for v, ns, _ in steps:
        bag = tuple(sorted((v,)+ns))
        total = np.zeros((2,)*len(bag), dtype=np.int64)
        keep = []
        for s, t in factors:
            if v in s:
                total += t.reshape(tuple(2 if u in s else 1 for u in bag))
            else:
                keep.append((s,t))
        z, o = np.moveaxis(total,bag.index(v),0)
        choice = o>z if maximum else o<z
        best = np.maximum(z,o) if maximum else np.minimum(z,o)
        if ns:
            keep.append((ns,best))
        else:
            constant += int(best)
        back.append((v,ns,choice))
        factors = keep
    mask = 0
    for v, ns, choice in reversed(back):
        if choice[tuple((mask>>j)&1 for j in ns)]:
            mask |= 1<<v
    return constant, mask


def eliminate(meter, row, coeff, graph, method):
    steps = meter.stage("order",schedule,graph,coeff,method)
    width = max(len(ns) for _,ns,_ in steps)
    additions = sum(2*k*(1<<(1+len(ns))) for _,ns,k in steps)
    out = {"width": width, "estimated_additions": additions, "order": [v for v,_,_ in steps],
           "accepted": width <= 18 and additions <= 80_000_000}
    if out["accepted"]:
        lo,lm = meter.stage("minimum",optimize,coeff,steps,False)
        hi,hm = meter.stage("maximum",optimize,coeff,steps,True)
        check = meter.stage("direct_recount", lambda:[recount(row,x) for x in (lm,hm)])
        if check != [lo,hi]:
            raise ValueError((row["id"],method,check,lo,hi))
        out.update(endpoints=check,masks=[lm,hm])
    return out


def extensions(rows):
    for row in rows:
        if not row["id"].endswith("/random/107/12"):
            continue
        vs = list(range(row["n"]))
        random.Random(107).shuffle(vs)
        pairs = list(map(list,zip(vs[::2],vs[1::2])))
        assert pairs[:12] == row["pairs"]
        for m in sorted({min(18,len(pairs)), min(24,len(pairs)), len(pairs)}):
            yield {**row,"id":row["id"].rsplit("/",1)[0]+f"/{m}","pairs":pairs[:m]}


def profile_scale(row, ref):
    c,comp = profile_compilation(row,False)
    def build_interaction(meter):
        return meter.stage("interaction_graph",interaction,c,len(row["pairs"]))
    (graph, structure), graph_time = measure(build_interaction)
    _, graph_memory = measure(build_interaction,memory=True)
    orders = {}
    for order in ORDERS:
        out,time = measure(eliminate,row,c,graph,order)
        _,mem = measure(eliminate,row,c,graph,order,memory=True)
        if order == "min_fill":
            if (out["width"],out["estimated_additions"]) != (ref["width"],ref["estimated_additions"]):
                raise ValueError(("Historical order mismatch",row["id"]))
        if out["accepted"] and ref["status"] == "solved" and out["endpoints"] != [ref["lo"],ref["hi"]]:
            raise ValueError(("Historical result mismatch",row["id"]))
        orders[order] = {**out,"ms":time,**mem}
    return {"id":row["id"],"pairs":len(row["pairs"]),"compile":comp,
            "interaction_build":{"ms":graph_time,**graph_memory},**structure,"orders":orders}


def summarize(primary, scale):
    median = statistics.median
    large = [r["projection"] for r in primary if r["projection"]["radius"]>=0.5]
    timings = {}
    for m in (8,12):
        group = [r for r in primary if r["pairs"] == m]
        timings[m] = {"compile_median_ms":median(r["compile"]["ms"]["total"] for r in group),
                      "compile_median_peak_KiB":median(r["compile"]["peak_bytes"] for r in group)/1024}
        for k in METHODS:
            timings[m][k] = {"median_ms":median(r["methods"][k]["ms"]["total"] for r in group),
                "median_peak_KiB":median(r["methods"][k]["peak_bytes"] for r in group)/1024,
                "median_stage_ms":{s:median(r["methods"][k]["ms"][s] for r in group)
                                   for s in group[0]["methods"][k]["ms"]}}
    projection = {"r_below_half":len(primary)-len(large),"remaining":len(large),
        "radius_range": [min(x["radius"] for x in large),max(x["radius"] for x in large)],
        "max_abs_residual_range":[min(x["max_abs_residual"] for x in large),max(x["max_abs_residual"] for x in large)]}
    for side in ("min","max"):
        gaps = [x[side]["gap_to_next_distinct_q"] for x in large if x[side]["gap_to_next_distinct_q"] is not None]
        ties = [x[side]["q_ties"] for x in large]
        projection[side] = {"tied_cases":sum(n>1 for n in ties),"ties_range":[min(ties),max(ties)],
            "gap_range":[min(gaps),max(gaps)],"median_gap":median(gaps),
            "gap_exceeds_twice_radius":sum(x[side]["gap_to_next_distinct_q"] is not None and
            x[side]["gap_to_next_distinct_q"]>2*x["radius"] for x in large),
            "worst_projected_regret":max(x[side]["worst_projected_regret"] for x in large)}
    return {"primary_cases":len(primary),"reconstructions":{k:sum(r["methods"][k]["reconstructed"] for r in primary)
            for k in ("original","integer")},"zeta_additions_each_route":sum(r["pairs"]*(1<<(r["pairs"]-1)) for r in primary),
            "changed_by_integer_rule":sum(r["methods"]["integer"]["reconstructed"]!=r["methods"]["original"]["reconstructed"] for r in primary),
            "projection":projection,"timings":timings,"accepted_extensions":{order:sum(row["orders"][order]["accepted"] for row in scale) for order in ORDERS}}


def draw(primary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.right":False,"axes.spines.top":False})
    fig, axes = plt.subplots(1,2,figsize=(8.1,3.3),layout="constrained")
    groups = list(dict.fromkeys(row["id"].split("/")[0] for row in primary))
    palette = {"direct":"#353B45","original":"#327895","integer":"#A74729"}
    ax = axes[0]
    y = np.arange(len(groups))
    for method,offset in (("original",-.17),("integer",.17)):
        counts = [sum(row["methods"][method]["reconstructed"] for row in primary if row["id"].split("/")[0]==group) for group in groups]
        bars = ax.barh(y+offset,counts,height=.28,color=palette[method],label=method.capitalize())
        ax.bar_label(bars,fontsize=8,padding=3)
    ax.set_yticks(y,["Aarhus","Lazega","Vickers–Chan","EU Air"])
    ax.invert_yaxis()
    ax.set_xlim(0,ax.get_xlim()[1]*1.12)
    ax.set_xlabel("Exact reconstructions (16 cases per network)")
    ax.set_title("(a) Screening workload",loc="left",fontweight="bold",fontsize=10)
    ax.legend(frameon=False,fontsize=8,loc="upper right")
    ax=axes[1]
    for i,method in enumerate(METHODS):
        for j,m in enumerate((8,12)):
            times=[row["methods"][method]["ms"]["total"] for row in primary if row["pairs"]==m]
            lo,mid,hi=np.percentile(times,[10,50,90])
            yy=j+(i-1)*.17
            ax.hlines(yy,lo,hi,color=palette[method],lw=1.5)
            ax.plot(mid,yy,["s","o","^"][i],color=palette[method],ms=5,label=method.capitalize() if j==0 else None)
    ax.set_yticks([0,1],["8 pairs","12 pairs"])
    ax.set_ylim(-.55,1.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10,numticks=6))
    ax.set_xlabel("Post-compilation time (ms)")
    ax.set_title("(b) Endpoint-only runtime",loc="left",fontweight="bold",fontsize=10)
    ax.legend(frameon=False,fontsize=8,loc="upper right")
    path.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(path,bbox_inches="tight",metadata={"CreationDate":None})
    plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repeats",type=int,default=7)
    cli.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent)
    cli.add_argument("--figure",type=Path,default=ROOT/"figures"/"quadratic_screening.pdf")
    args=cli.parse_args()
    if args.repeats<1:
        cli.error("--repeats must be positive")
    rows=records(ART/"data"/"instances.jsonl")
    old={r["id"]:r for r in records(ART/"recorded"/"projection_screen.jsonl")}
    scales={r["id"]:r for r in records(ART/"recorded"/"scale_results.jsonl")}
    result=[]
    for i,row in enumerate(rows):
        z=old[row["id"]]
        result.append(benchmark(row,[z["lo"],z["hi"]],z,args.repeats,i))
    counter=json.loads((ART/"recorded"/"reductions.json").read_text())["quadratic_witness"]
    counter.update(id="synthetic/walsh-counterexample",n=8)
    syn=benchmark(counter,[min(counter["truth"]),max(counter["truth"])],old[counter["id"]],args.repeats,len(result))
    scale=[profile_scale(row,scales[row["id"]]) for row in extensions(rows)]
    assert (len(result),len(scale))==(64,10)
    data={"environment":{"platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,
          "timed_trials_per_method":args.repeats,"scale_timed_trials_per_order":1,
          "timer":"perf_counter_ns; per-case trial median; rotated method order",
          "memory":"separate tracemalloc run; incremental above inputs, includes traced NumPy allocations; not RSS",
          "scale_caps":"schedule width <= 18 and estimated additions <= 80000000; no process virtual memory limit imposed in this portable rerun"},
          "summary":summarize(result,scale),"primary":result,"counterexample":syn,"extensions":scale}
    args.output_dir.mkdir(exist_ok=True,parents=True)
    dest=args.output_dir/"screening_scale_results.json"
    dest.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    draw(result,args.figure)
    print(json.dumps(data["summary"],indent=2))
    print(f"wrote {dest} and {args.figure}")


if __name__ == "__main__":
    main()
