#!/usr/bin/env bash
#SBATCH --job-name=argflow-icml-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=eval-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
# One CUDA sampler, with two CPU workers scoring the sampled genealogies.
python3 -B -u evaluate_all.py "$@"
exec python3 -B -u analyze.py
