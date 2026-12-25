#!/usr/bin/env bash
#SBATCH --job-name=argflow
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=train-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    set -- --seed-index "$SLURM_ARRAY_TASK_ID" "$@"
fi
exec python3 -B -u fit.py "$@"
