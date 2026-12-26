#!/usr/bin/env bash
# Run from the repository root. Select an interpreter via PYTHON if needed.
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exp=experiments/s4_conditional
run=results/runs/s4-pairs-2k-b8
unset ARGFLOW_RUN
for config in configs/s4-subtb.yaml configs/s4-conditional-2k.yaml configs/s4-conditional-beta1.yaml; do
    "$python_bin" fit.py --config "$config" --all-seeds
done
for seed in 17 27 37 47 57; do
    for model in subtb conditional beta1; do
        ck="$run/train/$seed/$model/step002000.pt"
        for stream in eval repeat; do
            master=421731
            if [[ "$stream" == repeat ]]; then master=718204; fi
            "$python_bin" -m experiments.s4_conditional.evaluate "$ck" --banks 8 \
                --master "$master" --out "$run/$stream/$model-$seed"
        done
    done
done
if [[ ! -f "$run/reference_paths.jsonl.gz" ]]; then
    "$python_bin" -m experiments.s4_conditional.reference_eval --prepare
fi
"$python_bin" -m experiments.s4_conditional.reference_eval --prefix "$exp/reference_initial" \
    "$run"/train/{17,27,37,47,57}/{subtb,conditional}/step000000.pt
"$python_bin" -m experiments.s4_conditional.reference_eval \
    "$run"/train/{17,27,37,47,57}/{subtb,conditional}/step002000.pt
"$python_bin" -m experiments.s4_conditional.reference_eval --prefix "$exp/reference_beta1" \
    "$run"/train/{17,27,37,47,57}/{subtb,beta1}/step002000.pt
"$python_bin" -m experiments.s4_conditional.heldout_pairs
"$python_bin" -m experiments.s4_conditional.heldout_pairs --out "$exp/heldout_beta1.csv" \
    "$run"/train/{17,27,37,47,57}/beta1/step002000.pt
"$python_bin" -m experiments.s4_conditional.summarize
