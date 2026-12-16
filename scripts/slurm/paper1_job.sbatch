#!/usr/bin/env bash
# One stage of run_paper1.sh as a SLURM job. Submitted by submit_paper1.sh, which sets
# STAGES (and SOUTHS_LIST for the array of cosmologies) through --export.
#SBATCH --job-name=hc_paper1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail

# ---- environment (edit CONDA_SH / CONDA_ENV in submit_paper1.sh or here)
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-hemicosmo}"
cd "$SLURM_SUBMIT_DIR"

# one worker per allocated CPU; numpy/NaMaster single-threaded inside each worker
export NTHREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# array job: this task's cosmology
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  read -r -a ALL <<< "$SOUTHS_LIST"
  export SOUTHS="${ALL[$SLURM_ARRAY_TASK_ID]}"
fi
echo "host $(hostname)  cpus $NTHREADS  stages [$STAGES]  souths [${SOUTHS:-config}]  $(date)"
bash scripts/run_paper1.sh
echo "finished $(date)"
