#!/usr/bin/env bash
# =====================================================================================
# submit_paper1.sh -- rerun paper 1 on Clemente with the CACHED simulations
#
#   bash scripts/slurm/submit_paper1.sh
#
# What it does (nothing to choose):
#   * 28 jobs at once: validation, the 25 cosmologies, the prediction with the simulated
#     covariance and with the Gaussian one. With the sims in cache/ each job is mostly
#     serial (Minuit + CAMB), so each one gets 8 CPUs and SLURM packs 7 per node
#     (56 CPUs): ~3-4 nodes for everything, no node is taken whole.
#   * when all of them finish OK: figures and tables (paper_plots/, paper_plots/tables/).
# Memory is not managed by SLURM here (RealMemory=1): 7 jobs per node is far below the
# 128 GB of a node. If a cache file were missing, that job would regenerate its sims with
# its 8 CPUs only (slow, but it cannot overload the node).
#
# Follow:  squeue -u $USER        Logs: slurm_logs/  and  results/logs/paper1_<RUN_ID>/
# Cancel:  scancel -u $USER
# =====================================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p slurm_logs

export CONFIG="${CONFIG:-configs/paper.toml}"
export RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M)}"
export CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
export CONDA_ENV="${CONDA_ENV:-hemicosmo}"
export FRESH=0
JOB=scripts/slurm/paper1_job.sbatch
RES=(--partition=batch --cpus-per-task=8 --time=1-00:00:00)

export SOUTHS_LIST="$(python - "$CONFIG" <<'PY'
import sys, tomllib
print(" ".join(tomllib.load(open(sys.argv[1], "rb"))["prediction"]["scan"]))
PY
)"
N=$(wc -w <<< "$SOUTHS_LIST")

v=$(sbatch --parsable "${RES[@]}" --job-name=hc_valid --export=ALL,STAGES=validation "$JOB")
a=$(sbatch --parsable "${RES[@]}" --job-name=hc_asym  --array=0-$((N - 1)) \
          --export=ALL,STAGES=asym "$JOB")
p=$(sbatch --parsable "${RES[@]}" --job-name=hc_pred  --export=ALL,STAGES=prediction "$JOB")
f=$(sbatch --parsable --partition=batch --cpus-per-task=2 --time=04:00:00 --job-name=hc_figs \
          --dependency=afterok:"$v":"$a":"$p" --export=ALL,STAGES="plots tables" "$JOB")

echo "RUN_ID $RUN_ID: validation $v, $N cosmologies $a, prediction $p -> figures/tables $f"
echo "follow: squeue -u ${USER:-$(whoami)}    |    logs: results/logs/paper1_$RUN_ID/"
