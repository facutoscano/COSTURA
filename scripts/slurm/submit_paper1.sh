#!/usr/bin/env bash
# =====================================================================================
# submit_paper1.sh -- run_paper1.sh on a SLURM cluster (Clemente), one job per stage:
#
#   validation  (1 node)  ->  asym: array, one node per cosmology (25)  ->  plots+tables
#                         ->  prediction (scan, sims + Gaussian covariance) ----^
#
#   bash scripts/slurm/submit_paper1.sh                 # reuse the cached sims
#   FRESH=1 bash scripts/slurm/submit_paper1.sh         # regenerate the sims too
#   PARALLEL=3 bash scripts/slurm/submit_paper1.sh      # at most 3 cosmologies at a time
#   TEST=1 bash scripts/slurm/submit_paper1.sh          # only 74H0 on 'small' (timing test)
#
# The validation job writes the shared caches (isotropic sims, fiducial mixed sky,
# workspaces) BEFORE the array starts, so the 25 jobs never write the same file.
# Run from the project root. Logs: slurm_logs/ and results/logs/paper1_<RUN_ID>/.
# =====================================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p slurm_logs

CONFIG="${CONFIG:-configs/paper.toml}"
PART="${PART:-batch}"
CPUS="${CPUS:-56}"                  # logical CPUs of a Clemente node (28 cores x 2 HT)
PARALLEL="${PARALLEL:-6}"           # concurrent cosmologies (6 nodes in 'batch')
export RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M)}"
export CONFIG CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
export CONDA_ENV="${CONDA_ENV:-hemicosmo}"
JOB=scripts/slurm/paper1_job.sbatch
COMMON=(--partition="$PART" --cpus-per-task="$CPUS" --exclusive)

SOUTHS_LIST="$(python - "$CONFIG" <<'PY'
import sys, tomllib
print(" ".join(tomllib.load(open(sys.argv[1], "rb"))["prediction"]["scan"]))
PY
)"
N=$(wc -w <<< "$SOUTHS_LIST")
export SOUTHS_LIST                  # passed to the jobs through --export=ALL

if [[ "${TEST:-0}" == "1" ]]; then
  export SOUTHS_LIST=74H0
  jid=$(sbatch --parsable --partition=small --cpus-per-task=56 --time=06:00:00 \
        --job-name=hc_test --export=ALL,STAGES=asym --array=0 "$JOB")
  echo "test job $jid (74H0 on 'small', 6 h max): watch slurm_logs/ and sacct -j $jid"
  exit 0
fi

v=$(sbatch --parsable "${COMMON[@]}" --time=1-00:00:00 --job-name=hc_valid \
      --export=ALL,STAGES=validation,FRESH="${FRESH:-0}" "$JOB")
a=$(sbatch --parsable "${COMMON[@]}" --time=3-00:00:00 --job-name=hc_asym \
      --dependency=afterok:"$v" --array=0-$((N - 1))%"$PARALLEL" \
      --export=ALL,STAGES=asym "$JOB")
p=$(sbatch --parsable "${COMMON[@]}" --time=1-00:00:00 --job-name=hc_pred \
      --dependency=afterok:"$v" --export=ALL,STAGES=prediction "$JOB")
f=$(sbatch --parsable --partition="$PART" --cpus-per-task=4 --time=02:00:00 \
      --job-name=hc_figs --dependency=afterok:"$a":"$p" \
      --export=ALL,STAGES="plots tables" "$JOB")

echo "RUN_ID $RUN_ID   validation $v -> asym $a (array 0-$((N - 1)), $PARALLEL at a time)"
echo "                prediction $p (after validation) -> figures/tables $f"
echo "follow:  squeue -u \$USER   |   sacct -j $v,$a,$p,$f --format=JobID,JobName,State,Elapsed,MaxRSS"
