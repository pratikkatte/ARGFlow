#!/usr/bin/env bash
# Use PYTHON=/path/to/python bash experiments/s4_ess5k/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset ARGFLOW_RUN
run=results/runs/s4-ess-5k-b8
arms=(subtb conditional ess prefix adaptive-ess)
for arm in "${arms[@]}"; do
    "$py" fit.py --config "configs/s4-$arm-5k.yaml" --all-seeds
done
ref=results/runs/s4-pairs-2k-b8
if [[ ! -f "$ref/reference_paths.jsonl.gz" || ! -f "$ref/reference.json" || ! -f "$ref/reference_tmrca.npz" ]]; then
    "$py" -m experiments.s4_conditional.reference_eval --prepare
fi
for seed in 17 27 37 47 57; do
    for arm in "${arms[@]}"; do
        "$py" -m experiments.s4_ess5k.evaluate "$run/train/$seed/$arm/step005000.pt"
    done
done
"$py" -m experiments.s4_ess5k.summarize "${arms[@]}"
"$py" -m experiments.s4_ess5k.sensitivity
"$py" -m experiments.s4_ess5k.learning
"$py" -m experiments.s4_conditional.heldout_pairs --out "$run/adaptive-ess-reports/heldout_pairs.csv" \
    "$run"/train/{17,27,37,47,57}/{subtb,conditional,ess,prefix,adaptive-ess}/step005000.pt
"$py" -m experiments.s4_ess5k.normalization
"$py" -m experiments.s4_ess5k.gradients
"$py" -m experiments.s4_ess5k.fresh_gradients --workers 4
"$py" -m experiments.s4_ess5k.clipping
