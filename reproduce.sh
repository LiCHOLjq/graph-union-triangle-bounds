#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:---full}
case "$mode" in --primary|--full) ;; *) echo "Usage: bash reproduce.sh [--primary|--full]" >&2; exit 2;; esac
py=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" -B "$root/verify.py"
work=$(mktemp -d "${TMPDIR:-/tmp}/union-triangles.XXXXXXXX")
export MPLCONFIGDIR="$work/.mpl"
echo "Output directory: $work"
while IFS= read -r line; do
    file=${line#*  }
    mkdir -p -- "$work/$(dirname -- "$file")"
    cp -- "$root/$file" "$work/$file"
done < "$root/SHA256SUMS"
cp "$root/SHA256SUMS" "$work/"
cd "$work"
if [[ -n ${SOURCE_ARCHIVES:-} ]]; then
    "$py" -B prepare_data.py --archives "$SOURCE_ARCHIVES"
else
    "$py" -B prepare_data.py
fi
mkdir primary
cp artifact/code/*.py artifact/code/frontier_kernel.cpp artifact/data/instances.jsonl primary/
(
    cd primary
    "$py" solve.py instances.jsonl results.jsonl
    "$py" frontier.py instances.jsonl frontier_results.jsonl
    "$py" verify_independent.py instances.jsonl > oracle_results.json
    "$py" reductions.py reductions.json
    "$py" walsh.py instances.jsonl walsh_results.jsonl
    "$py" projection_screen.py instances.jsonl results.jsonl reductions.json projection_screen.jsonl
    "$py" scale.py instances.jsonl results.jsonl scale_results.jsonl
    "$py" check.py
)
"$py" "$root/verify.py" --primary "$work/primary"
if [[ "$mode" == --full ]]; then
    "$py" experiments/lp_milp.py --verify-only
    "$py" experiments/lp_milp.py --time-limit 120
    "$py" experiments/solver_memory.py --time-limit 120
    "$py" experiments/solver_control_oracle.py
    "$py" experiments/attribute_blocks.py
    "$py" experiments/search_stability.py --repeats 100
    "$py" experiments/screening_scale.py --repeats 7
    "$py" figures/concept_figures.py
    "$py" figures/plot_experiments.py
    "$py" compare_experiments.py "$root" "$work"
fi
echo "Completed $mode replay in $work"
