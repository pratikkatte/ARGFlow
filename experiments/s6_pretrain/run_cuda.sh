#!/usr/bin/env bash
# Run from a GPU allocation. All generated data and checkpoints stay under RUN.
set -euo pipefail

usage() { echo "Usage: bash experiments/s6_pretrain/run_cuda.sh RUN [--smoke] [--resume]" >&2; exit 2; }
[[ $# -gt 0 && $1 != -* ]] || usage
run=$1
shift
smoke=0
resume=0
for arg in "$@"; do
    case "$arg" in
        --smoke) smoke=1 ;;
        --resume) resume=1 ;;
        *) usage ;;
    esac
done
[[ $run = /* ]] || run="$PWD/$run"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
py=${PYTHON:-python}
workers=${WORKERS:-4}
cache=${CACHE:-cpu}
chunk=${CHUNK:-2048}
if [[ -e $run && $resume == 0 ]]; then
    echo "Choose a new RUN directory or pass --resume for $run" >&2
    exit 1
fi
if [[ $resume == 1 && ! -f "$run/data/s6-pretrain-manifest.json" ]]; then
    echo "Missing S6 dataset in $run" >&2
    exit 1
fi

train=59000
valid=5000
epochs=500
batch=128
stop=5000
if [[ $smoke == 1 ]]; then
    cache=${CACHE:-cuda}
    batch=16
    train=32
    valid=8
    epochs=1
    stop=34  # Exercise replay after the first 32 updates.
fi

tracking=()
if [[ ${WANDB_MODE:-online} != disabled ]]; then
    tracking=(--wandb-project "${WANDB_PROJECT:-ARGFlow}")
    "$py" -c 'import wandb'
fi

# Fail early on a CPU-only node or a numerical mismatch.
"$py" -m experiments.s6_pretrain.benchmark --device cuda --batch "$batch" --chunk "$chunk"
if [[ $resume == 0 ]]; then
    "$py" -m experiments.s6_pretrain.generate "$run/data" --workers "$workers" \
        --train-size "$train" --valid-size "$valid"
fi

pre=(--device cuda)
if [[ $resume == 1 && -f "$run/pretrain/latest.pt" ]]; then
    pre+=(--resume)
fi
"$py" -m experiments.s6_pretrain.supervised "$run/pretrain" "${tracking[@]}" \
    --data-dir "$run/data" --train-size "$train" --valid-size "$valid" \
    --workers "$workers" --cache "$cache" --epochs "$epochs" --batch "$batch" --chunk "$chunk" "${pre[@]}"

fine=(--initial-policy "$run/pretrain/best.pt")
if [[ $resume == 1 && -f "$run/warm/latest.pt" ]]; then
    fine=(--resume)
    if [[ $smoke == 1 ]]; then stop=35; fi
fi
"$py" -m experiments.s6_pretrain.finetune "$run/warm" "${tracking[@]}" --stop "$stop" "${fine[@]}"
if [[ $stop == 34 ]]; then
    "$py" -m experiments.s6_pretrain.finetune "$run/warm" "${tracking[@]}" --resume --stop 35
fi
