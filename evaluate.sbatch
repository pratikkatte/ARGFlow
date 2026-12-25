#!/usr/bin/env bash
#SBATCH --job-name=argflow-e55-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=eval-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
# Reserve four cores for the two pairs of reconstruction workers.
python3 -B -u evaluate_all.py --workers 12
exec python3 -B -u analyze.py
