#!/bin/bash
# Run one pipeline step as a Slurm job, from the repository root:
#   sbatch slurm/step.sbatch pipeline/03_visual_check.py [args]
# Cluster-specific options come from the environment, so nothing here is tied to one machine:
#   SBATCH_ACCOUNT, SBATCH_PARTITION, SBATCH_CONSTRAINT  (read by sbatch itself, see README)
#   GEDI_PYTHON   interpreter of the project environment (default: venv/bin/python)
#   GEDI_DATA_DIR monthly Parquet files (default: data/)
# Resources fit the heaviest step (05_animation: 4 cores for matplotlib + ffmpeg, ~2.5 min).
#SBATCH -J gedi-step
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[[ $# -ge 1 ]] || { echo "usage: sbatch slurm/step.sbatch <script.py> [args]" >&2; exit 2; }
echo "$(date -Is) ${SLURM_JOB_ID:-local} on $(hostname): $*"
"${GEDI_PYTHON:-venv/bin/python}" -u "$@"
