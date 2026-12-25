#!/usr/bin/env bash
#SBATCH --job-name=argflow-icml
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=train-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
task=${SLURM_ARRAY_TASK_ID:?Expected a Slurm job array}
exec python3 -B -u fit.py --seed-index "$task" "$@"
