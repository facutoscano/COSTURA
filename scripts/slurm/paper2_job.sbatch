#!/usr/bin/env bash
# One step of run_paper2_steps12.sh as a SLURM job. Submitted by submit_paper2_steps12.sh,
# which sets STEP (and, for arrays, the item = SLURM_ARRAY_TASK_ID) through --export.
#SBATCH --job-name=hc_paper2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail

source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-costura}"
cd "$SLURM_SUBMIT_DIR"

# one simulation worker per allocated CPU; numpy/NaMaster single-threaded inside each worker
export NTHREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "host $(hostname)  cpus $NTHREADS  step $STEP ${SLURM_ARRAY_TASK_ID:-}  $(date)"
bash scripts/run_paper2_steps12.sh "$STEP" ${SLURM_ARRAY_TASK_ID:-}
echo "finished $(date)"
