#!/usr/bin/env bash
# =====================================================================================
# submit_paper2_steps12.sh -- paper 2, steps 1 and 2 on Clemente
#
#   bash scripts/slurm/submit_paper2_steps12.sh
#
# Nothing to choose. Jobs and dependencies (see run_paper2_steps12.sh for why):
#
#   c_warm  common mask, 74H0: creates the common-mask caches     28 CPUs
#     +-> c_asym x10  the other H0 / omega_c cosmologies           16 CPUs each
#     +-> c_valid     null test with the common mask                8 CPUs
#     +-> c_pred      Fisher scan (sims covariance)                 2 CPUs
#     +-> d_pred      horizons, Fisher (radii and diameters)        2 CPUs
#           +-> d_asym   horizons, simulations                     28 CPUs
#   q_pred  quadrants, Fisher (3 orders); creates the window       2 CPUs
#           coupling matrices of the quadrants
#     +-> q_warm  quadrants, geographic order: creates the null    28 CPUs
#           +-> q_asym x2   two permutations                       16 CPUs each
#   plots   paperII_plots/ when everything above has ended (even if something failed)
#
# These runs GENERATE simulations (nothing is cached yet for these geometries), so the
# sim jobs get many CPUs; each one fits in half a node (56 CPUs). The longest jobs are
# submitted first, so they get the first slots if the cluster limits the running jobs.
# Before submitting: the Planck common mask must be in data/ (configs/paper.toml [paths]).
#
# Follow:  squeue -u $USER        Logs: slurm_logs/  and  results/logs/paper2_<RUN_ID>/
# Cancel:  scancel -u $USER
# =====================================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p slurm_logs

export RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M)}"
export CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
export CONDA_ENV="${CONDA_ENV:-costura}"
JOB=scripts/slurm/paper2_job.sbatch
D=scripts/run_paper2_steps12.sh

python - <<'PY'
import sys, tomllib, os
s = tomllib.load(open("configs/paper.toml", "rb"))["paths"]
m = s["common_mask"]
p = m if os.path.isabs(m) else os.path.join(s.get("data_dir", "data"), m)
if not os.path.exists(p):
    sys.exit(f"Planck common mask not found: {p}  (download it from the PLA, or fix [paths])")
PY

sub() {   # sub <name> <cpus> <time> [extra sbatch args...] -> job id
  local name=$1 cpus=$2 time=$3; shift 3
  sbatch --parsable --partition=batch --cpus-per-task="$cpus" --time="$time" \
         --job-name="$name" "$@" "$JOB"
}
NC=$(bash $D n_items c_asym)
NQ=$(bash $D n_items q_asym)

cw=$(sub p2_c_warm 28 3-00:00:00 --export=ALL,STEP=c_warm)
qp=$(sub p2_q_pred  2 1-00:00:00 --export=ALL,STEP=q_pred)
qw=$(sub p2_q_warm 28 3-00:00:00 --dependency=afterok:$qp --export=ALL,STEP=q_warm)
ca=$(sub p2_c_asym 16 3-00:00:00 --array=0-$((NC - 1)) --dependency=afterok:$cw --export=ALL,STEP=c_asym)
qa=$(sub p2_q_asym 16 3-00:00:00 --array=0-$((NQ - 1)) --dependency=afterok:$qw --export=ALL,STEP=q_asym)
dp=$(sub p2_d_pred  2 1-00:00:00 --dependency=afterok:$cw --export=ALL,STEP=d_pred)
da=$(sub p2_d_asym 28 3-00:00:00 --dependency=afterok:$dp --export=ALL,STEP=d_asym)
cv=$(sub p2_c_valid 8 0-12:00:00 --dependency=afterok:$cw --export=ALL,STEP=c_valid)
cp=$(sub p2_c_pred  2 1-00:00:00 --dependency=afterok:$cw --export=ALL,STEP=c_pred)
pl=$(sub p2_plots   2 0-04:00:00 --dependency=afterany:$cw:$qw:$qp:$ca:$qa:$dp:$da:$cv:$cp \
         --export=ALL,STEP=plots)

echo "RUN_ID $RUN_ID"
echo "  step 1  common mask : warm $cw -> sims $ca (x$NC), validation $cv, Fisher $cp"
echo "  step 2a quadrants   : Fisher $qp -> warm $qw -> permutations $qa (x$NQ)"
echo "  step 2b horizons    : Fisher $dp (after $cw) -> sims $da"
echo "  figures             : $pl (when all of the above have ended)"
echo "follow: squeue -u ${USER:-$(whoami)}    |    logs: results/logs/paper2_$RUN_ID/"
