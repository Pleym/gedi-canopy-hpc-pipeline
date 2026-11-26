#!/bin/bash
# Step 2, the long one: download GEDI L2A subset to France, one Parquet file per month.
#   sbatch slurm/download.sbatch                 all leaf-on months 2019–2026 (~6 h, resumable)
#   sbatch slurm/download.sbatch --month 2021-07 --max-results 1   one-granule test
# Network-bound (NASA Harmony), so 2 cores and 4 GB are enough. Re-submit after a timeout: finished
# months are skipped. Needs internet on the compute node and an Earthdata token (README, "Credentials").
#SBATCH -J gedi-download
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
echo "$(date -Is) ${SLURM_JOB_ID:-local} on $(hostname): download $*"
"${GEDI_PYTHON:-venv/bin/python}" -u pipeline/02_download_gedi.py "$@"
