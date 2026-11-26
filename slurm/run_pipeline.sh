#!/usr/bin/env bash
# Submit the whole pipeline as a chain of Slurm jobs. Each step starts only if the one it depends on
# succeeded (afterok); steps 4, 5 and 6 run side by side once the visual check has passed.
#
#   bash slurm/run_pipeline.sh              everything, from the granule search to the web page
#   bash slurm/run_pipeline.sh --from 3     reuse data/ and start at the visual check
#
# Step 2 skips months already on disk, so a full re-run on existing data takes minutes, not hours.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

from=1
[[ ${1:-} == "--from" ]] && from=${2:?"--from needs a step number"}

submit() {  # submit NAME DEPENDENCY SCRIPT [ARGS...]; prints the job id
  local name=$1 dep=$2; shift 2
  sbatch --parsable -J "$name" ${dep:+--dependency=afterok:$dep} "$@"
}

j1="" j2=""
(( from <= 1 )) && j1=$(submit gedi-01-granules "" slurm/step.sbatch pipeline/01_list_granules.py)
(( from <= 2 )) && j2=$(submit gedi-02-download "$j1" slurm/download.sbatch)
j3=$(submit gedi-03-check "$j2" slurm/step.sbatch pipeline/03_visual_check.py)
j4=$(submit gedi-04-map "$j3" slurm/step.sbatch pipeline/04_static_map.py)
j5=$(submit gedi-05-video "$j3" slurm/step.sbatch pipeline/05_animation.py)
j6=$(submit gedi-06-web "$j3" slurm/step.sbatch pipeline/06_export_web.py)
j7=$(submit gedi-07-site "$j6" slurm/step.sbatch site/build_site.py)

echo "submitted: ${j1:+01=$j1 }${j2:+02=$j2 }03=$j3 04=$j4 05=$j5 06=$j6 site=$j7"
echo "follow with: squeue -u \$USER ; logs in logs/<name>-<jobid>.out"
