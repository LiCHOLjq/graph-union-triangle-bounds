# Exact bounds on triangle counts in graph unions under pairwise vertex alignment

This repository contains the source code, experimental design, measured results and certificates for computing the attainable minimum and maximum number of triangles in the simple union of two graphs when selected vertex labels may be swapped in disjoint pairs.

## Inspect the published data

- `artifact/data/pair_design.jsonl` lists the ordered pairs for all 64 primary configurations. Bit zero controls the first pair. `artifact/recorded/protocol.md` describes the experimental design.
- `artifact/recorded/` contains exact endpoints and witness masks, independent alignment-by-alignment counts for eight configurations, sparse-polynomial results, heuristic baselines, quadratic screening, scale experiments and synthetic reduction checks.
- `experiments/solver_results.jsonl` and `experiments/solver_results_certificates.jsonl.gz` contain the solver results and saved rational bound certificates. The same directory contains the independently enumerated cut-control graphs, stage memory measurements, repeated search trajectories, matched-budget summaries, projection diagnostics, elimination-order comparisons and aggregate attribute-blocking results.
- `figures/` contains the six paper figures and plotting code. `experiments/screening_scale.py` and `experiments/search_stability.py` generate the screening and search panels.

The four upstream networks are obtained directly from the cited repositories. Their precise commits and member hashes appear in [sources.json](sources.json). Please read [data sources and use terms](DATA_SOURCES.md). The public package excludes raw node attributes, upstream network archives, names of network participants and individual-level attribute block assignments.

## Reproduce

The reference environment was x86-64 Linux, CPython 3.12.3, GNU C++ 13.3 with libstdc++ (C++17), NumPy 2.5.4, SciPy 1.18.1 and Matplotlib 3.10.9. The memory experiment uses Linux resource accounting. GNU C++ and libstdc++ implement the reference random search trajectories. Hardware and solver settings affect time, memory and tie-breaking. Install the Python dependencies into a local environment and keep the numerical libraries on one thread.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify.py
bash reproduce.sh --full
```

The runner creates and prints a new temporary output directory. It retrieves the pinned sources, checks every upstream member against its recorded digest, checks the regenerated graph inputs against the frozen hash, reruns the primary study and compares all seven primary output files on deterministic fields. The full run also replays the published rational certificates, reruns the solver comparisons, checks witnesses, regenerates control and search results and redraws figures. Published measurements remain in the checkout. For just the primary experiment, use `bash reproduce.sh --primary`. To run offline with previously obtained snapshots, set `SOURCE_ARCHIVES` to an absolute directory with one `NETWORK/source.zip` file for each network in the manifest.

To check saved certificates without rerunning every optimizer:

```sh
python -B prepare_data.py
python -B experiments/lp_milp.py --verify-only
```

This creates a local copy of the networks under the ignored `artifact/data/inputs/` directory. The reconstructed graph inputs and ID mappings are also ignored by Git. The published synthetic graphs and measurements can be inspected without downloading a network. Source attributions and third-party licenses remain applicable to the corresponding data.
