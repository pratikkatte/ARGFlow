#!/usr/bin/env bash
#SBATCH --job-name=argflow-e55
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=train-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
seeds=(17 27 37 47 57)
arms=(A B)
task=${SLURM_ARRAY_TASK_ID:?Expected a Slurm job array}
if [[ ! "$task" =~ ^[0-9]$ ]]; then
    echo "Expected array index 0 through 9" >&2
    exit 2
fi
exec python3 -B -u fit.py "${arms[task % 2]}" "${seeds[task / 2]}" "$@" --device cuda
