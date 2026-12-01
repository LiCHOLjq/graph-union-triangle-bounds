"""Linux peak RSS and end-to-end wall time for isolated LP and MILP runs."""

import argparse
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path
from time import perf_counter


DEFAULT_CASES = [
    "Lazega-Law-Firm/random/107/24",
    "Lazega-Law-Firm/random/107/35",
    "EU-Air-Transportation-Multiplex/random/107/92",
]


def measure(case_id, method, time_limit):
    import resource
    from scipy.optimize import OptimizeWarning
    import lp_milp as exp

    def peak():
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    # Linux reports a process-wide high-water mark in KiB across native threads.
    initial = peak()
    archive = exp.ARTIFACT
    ext = next(r for r in exp.read_jsonl(archive/"recorded/scale_results.jsonl")
               if r["id"]==case_id and r["cohort"]=="follow_up")
    reference_id = case_id.rsplit("/",1)[0]+"/12"
    with (archive/"data/instances.jsonl").open(encoding="utf-8") as file:
        row = next(row for row in map(json.loads,file) if row["id"]==reference_id)
    row.update(id=case_id,pairs=ext["pairs"])
    warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=OptimizeWarning)
    warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
    result = dict(id=case_id,method=method,system=platform.platform(),python=platform.python_version(),
                  scipy=exp.scipy.__version__,numpy=exp.np.__version__,rss_unit="KiB",
                  time_limit_per_direction_s=time_limit,solver_threads=1,
                  post_import_peak_rss=initial)
    options = {"time_limit":time_limit,"threads":1}
    start = perf_counter()
    groups,constant = exp.compile_tables(row)
    result["post_compile_peak_rss"] = peak()
    model = (exp.build_lp(groups) if method=="lp"
             else exp.build_milp(groups,len(row["pairs"]),constant))
    result["post_build_peak_rss"] = peak()
    for side,sign in [("min",1),("max",-1)]:
        if method=="lp":
            value,proof = exp.solve_lp(row,model,constant,sign,options)
            if "safe_bound" in value:
                bound = exp.replay_bound(groups,constant,sign,proof)
                if bound!=value["safe_bound"]:
                    raise ValueError(f"Certificate replay failed for {case_id} ({side})")
        else:
            value = exp.solve_milp(row,model,sign,options)
        result[side] = value
        result["post_"+side+"_peak_rss"] = peak()
    result["end_to_end_wall_s"] = perf_counter()-start
    result["process_peak_rss"] = peak()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("solver_memory.jsonl"))
    parser.add_argument("--time-limit",type=float,default=120)
    parser.add_argument("--case",action="append",help="Exact extension ID; repeat for several.")
    parser.add_argument("--worker",choices=("lp","milp"),help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("This measurement uses Linux ru_maxrss in KiB.")
    if args.worker:
        print(json.dumps(measure(args.case[0],args.worker,args.time_limit)))
        return
    environment = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",encoding="utf-8") as out:
        for case in args.case or DEFAULT_CASES:
            for method in ("lp","milp"):
                command = [sys.executable,"-B",str(Path(__file__).resolve()),"--worker",method,
                           "--case",case,"--time-limit",str(args.time_limit)]
                run = subprocess.run(command,capture_output=True,text=True,check=True,env=environment)
                record = json.loads(run.stdout)
                print(json.dumps(record),file=out,flush=True)
                print(case,method,record["process_peak_rss"],"KiB",flush=True)


if __name__=="__main__":
    main()
