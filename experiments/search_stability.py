"""Repeat archived search trajectories and compute exact without-replacement success.

From the repository root: python3 experiments/search_stability.py --repeats 100
Needs Python 3.9+, GNU C++17 (libstdc++ distributions) and Matplotlib for plotting.
Use --no-plot to compute with the standard library alone or --plot-only to redraw.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from functools import lru_cache
from math import comb
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARTIFACT = ROOT / "artifact"
sys.path.insert(0, str(ARTIFACT / "code"))
sys.dont_write_bytecode = True
from solve import compile_factors, coefficients, transform


CAPS = {8: (16, 32, 64, 96, 128, 160, 192, 224, 256),
        12: (64, 128, 256, 384, 512, 640, 768, 1024, 4096)}


def load_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=None)
def uniform_probability(n, a, b, k):
    if a == n:  # Constant objective, one visit gives both endpoints.
        return float(k > 0)
    ways = comb(n, k)
    # All operations preceding the final division are exact integer arithmetic.
    return (ways - comb(n-a, k) - comb(n-b, k) + comb(n-a-b, k)) / ways


def both_by(low, high, k):
    return int(0 < low <= k and 0 < high <= k)


def seed_for(case, index):
    tag = f"search-stability-v1|{case}|{index}"
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "big")


def search(case, reference, original, executable, repeats):
    name = case["id"]
    network, rule, pairing_seed, bit_string = name.split("/")
    bits = int(bit_string)
    factors, _ = compile_factors(case)
    objective = coefficients(factors, bits, 0)
    transform(objective)
    low, high = min(objective), max(objective)
    assert (low, high) == (reference["lo"], reference["hi"])
    n, a, b = len(objective), objective.count(low), objective.count(high)
    seeds = [original["seed"]] + [seed_for(name, i) for i in range(1, repeats+1)]
    assert len(set(seeds)) == len(seeds)
    lines = [f"{bits} {len(seeds)}", " ".join(map(str, objective)), *map(str, seeds)]
    result = subprocess.run([str(executable)], input="\n".join(lines)+"\n", text=True,
                            capture_output=True, check=True)
    output = result.stdout.splitlines()
    assert len(output) == len(seeds)
    info = dict(id=name, network=network, pairing=rule, pairing_seed=int(pairing_seed),
                pairs=bits, alignments=n, low=low, high=high, minimizers=a, maximizers=b)
    trials = []
    for index, (line, seed) in enumerate(zip(output, seeds)):
        k, hl, hh, ul, uh, *masks = map(int, line.split())
        if index == 0:
            assert original["hill"]["unique_calls"] == k == original["uniform"]["unique_calls"]
            for method, ranks, witness in (("hill", (hl, hh), masks[:2]),
                                            ("uniform", (ul, uh), masks[2:])):
                for key, rank, mask in zip(("lo", "hi"), ranks, witness):
                    attained = original[method][key] == reference[key]
                    assert bool(rank) == attained, (name, method, key)
                    if attained:
                        assert original[method][key+"_mask"] == mask
        trials.append(dict(id=name, run=index, seed=seed, budget=k, hill_first_low=hl,
                           hill_first_high=hh, uniform_first_low=ul, uniform_first_high=uh,
                           hill_both=both_by(hl, hh, k), uniform_both=both_by(ul, uh, k),
                           uniform_probability=uniform_probability(n,a,b,k)))
    return info, trials


def summarize_curve(infos, trials):
    rows = []
    for bits, caps in CAPS.items():
        names = [name for name, info in infos.items() if info["pairs"] == bits]
        repeated = [run for name in names for run in trials[name] if run["run"] > 0]
        # Pointwise match the uniform budget to the hill run if it stopped early.
        for cap in caps:
            counts = [0, 0, 0.0, 0]
            for run in repeated:
                info = infos[run["id"]]
                k = min(cap, run["budget"])
                counts[0] += both_by(run["hill_first_low"], run["hill_first_high"], k)
                counts[1] += both_by(run["uniform_first_low"], run["uniform_first_high"], k)
                counts[2] += uniform_probability(info["alignments"], info["minimizers"],
                                                  info["maximizers"], k)
                counts[3] += k
            n = len(repeated)
            rows.append(dict(pairs=bits, budget_cap=cap, configurations=len(names), runs=n,
                             mean_actual_budget=counts[3]/n, hill_both=counts[0]/n,
                             uniform_both=counts[1]/n, uniform_expected=counts[2]/n))
    return rows


def summarize_widths(original):
    groups = defaultdict(list)
    for r in original:
        net, rule, _, bits = r["id"].split("/")
        groups[net,rule,int(bits)].append(r)
    rows = []
    for (net, rule, bits), group in groups.items():
        out = dict(network=net, pairing=rule, pairs=bits, configurations=len(group))
        assert len(group) == 4
        for field, kind in (("triangle_bounds", "triangle"), ("scope_bounds", "grouped")):
            reduction = []
            for r in group:
                lower, upper = r[field]
                assert upper > lower
                reduction.append(1-(r["hi"]-r["lo"])/(upper-lower))
            out[kind+"_reduction_median"] = median(reduction)
            out[kind+"_reduction_min"] = min(reduction)
            out[kind+"_reduction_max"] = max(reduction)
        rows.append(out)
    return rows


def run_all(repeats, cxx):
    cases = load_rows(ARTIFACT / "data" / "instances.jsonl")
    exact = {r["id"]: r for r in load_rows(ARTIFACT / "recorded" / "results.jsonl")}
    original = {r["id"]: r for r in load_rows(ARTIFACT / "recorded" / "frontier_results.jsonl")}
    assert len(cases) == len(exact) == len(original) == 64
    infos, trials = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        executable = Path(tmp) / "search_trace"
        subprocess.run([cxx, "-std=c++17", "-O2", str(HERE/"search_trace.cpp"), "-o",
                        str(executable)], check=True)
        for case in cases:
            name = case["id"]
            info, runs = search(case, exact[name], original[name], executable, repeats)
            recorded, new_runs = runs[0], runs[1:]
            info.update(original_budget=recorded["budget"], original_hill=recorded["hill_both"],
                        original_uniform=recorded["uniform_both"],
                        original_uniform_probability=recorded["uniform_probability"],
                        repeat_runs=repeats, repeat_mean_budget=mean(r["budget"] for r in new_runs),
                        repeat_hill=mean(r["hill_both"] for r in new_runs),
                        repeat_uniform=mean(r["uniform_both"] for r in new_runs),
                        repeat_uniform_probability=mean(r["uniform_probability"] for r in new_runs))
            infos[name], trials[name] = info, runs
    write_csv("search_trials.csv", [r for runs in trials.values() for r in runs])
    write_csv("search_instances.csv", list(infos.values()))
    write_csv("search_curve.csv", summarize_curve(infos, trials))
    write_csv("search_width_strata.csv", summarize_widths(exact.values()))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.lines import Line2D
    with (HERE / "search_curve.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(5.52, 2.47), sharey=True)
        fig.subplots_adjust(left=.124, right=.985, bottom=.235, top=.73, wspace=.13)
        blue, rust = "#176379", "#943F1D"
        for ax, bits in zip(axes, (8,12)):
            points = [r for r in rows if int(r["pairs"]) == bits]
            # Beyond the largest completed trajectory the curves are constant.
            # The CSV additionally includes the full domain as a terminal check.
            points = [r for r in points if bits == 8 or int(r["budget_cap"]) <= 1024]
            xs = [int(r["budget_cap"]) for r in points]
            for field, style, color, marker in (("hill_both","-", blue,"o"),
                    ("uniform_expected","--",rust,None), ("uniform_both","none",rust,"s")):
                ax.plot(xs, [float(r[field]) for r in points], ls=style, color=color,
                        marker=marker, markersize=3.9, markerfacecolor="white", linewidth=1.2)
            ax.set_title(f"{bits} pairs", fontsize=9, fontweight="bold", pad=3)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#D7DCDE", linewidth=.55)
            ax.set_ylim(-.03, 1.05)
            ax.set_xticks([0,64,128,192,256] if bits == 8 else [0,256,512,768,1024])
            ax.tick_params(labelsize=7.7)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        fig.text(.02,.49,"Runs finding both endpoints", rotation=90, va="center", fontsize=8.4)
        fig.text(.55,.06,"Cap on distinct evaluations per run", ha="center", fontsize=8.5)
        handles = [Line2D([],[],color=blue, marker="o", mfc="white", ms=4, label="Local search"),
                   Line2D([],[],color=rust, marker="s", mfc="white", ls="none", ms=4, label="Uniform"),
                   Line2D([],[],color=rust, ls="--", label="Uniform (exact probability)")]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(.53,1.005), columnspacing=1.45, handlelength=1.7)
        fig.savefig(ROOT / "figures" / "search_stability.pdf",
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--cxx", default="g++")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true")
    mode.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not args.plot_only:
        run_all(args.repeats, args.cxx)
    if not args.no_plot:
        plot()
