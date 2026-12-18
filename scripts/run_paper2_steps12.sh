#!/usr/bin/env bash
# =====================================================================================
# run_paper2_steps12.sh -- paper 2, steps 1 and 2
#   step 1  the paper-1 hemispheres with the Planck common mask   (configs/commonmask.toml)
#   step 2  the FG2021 cosmologies in four quadrants                (configs/quadrants.toml)
#           and in discs that follow the horizons                   (configs/horizons.toml)
#
#   bash scripts/run_paper2_steps12.sh all          # everything, in a safe order (one machine)
#   bash scripts/run_paper2_steps12.sh c_pred       # one step
#   bash scripts/run_paper2_steps12.sh c_asym 2     # one item of a step with a list
#   bash scripts/run_paper2_steps12.sh list
# On Clemente: scripts/slurm/submit_paper2_steps12.sh (one SLURM job per step / item).
#
# ORDER MATTERS. The caches (simulations, NaMaster workspaces, window coupling matrices)
# have no file locking: two jobs that create the same cache file at the same time corrupt
# it. So each new geometry starts with ONE job that creates its shared caches, and the
# other jobs of that geometry start after it:
#   c_warm -> c_asym (array), c_valid, c_pred, d_pred -> d_asym
#   q_pred -> q_warm -> q_asym (array)
# Logs: results/logs/paper2_<RUN_ID>/<step>.log (+ each script's own log next to its npz).
# =====================================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-python -u}"
STAMP="${RUN_ID:-$(date +%Y%m%d_%H%M)}"
LOGDIR="results/logs/paper2_${STAMP}"
mkdir -p "$LOGDIR"
THR=()
[[ -n "${NTHREADS:-}" ]] && THR=(--n_threads "$NTHREADS")

CM=configs/commonmask.toml
QD=configs/quadrants.toml
HZ=configs/horizons.toml
# step 1: the first one also creates the caches of the common-mask geometry
C_WARM=74H0
C_SOUTHS=(62H0 65H0 68.5H0 71H0 1110omc 1150omc 1178omc 1234omc 1262omc 1302omc)
# step 2a: NE NW SE SW. The first is the geographic one (and creates the quadrant null);
# with equal weights the others must give the same bias (permutation test)
Q_WARM="FGall H1 H3 H2"
Q_PERMS=("H1 FGall H2 H3" "H2 H3 FGall H1")
# step 2b: FG2021 sizes read as diameters (prediction only)
D_DIAM="30 35 20"

run() {   # run <log name> <command...>
  local log="$LOGDIR/$1.log"; shift
  echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGDIR/commands.txt"
  "$@" 2>&1 | tee "$log"
}
item() {  # item <index> <array...>: one element, with a clear error if out of range
  local i=$1; shift
  local a=("$@")
  [[ "$i" =~ ^[0-9]+$ && "$i" -lt ${#a[@]} ]] || { echo "item $i out of range (0..$((${#a[@]}-1)))" >&2; exit 2; }
  echo "${a[$i]}"
}

# ---------------------------------------------------------------- step 1: common mask
c_warm()  { run c_asym_$C_WARM $PY scripts/run_asymmetry.py --config $CM --south $C_WARM ${THR[@]+"${THR[@]}"}; }
c_asym()  { local s; s=$(item "$1" "${C_SOUTHS[@]}")
            run c_asym_$s $PY scripts/run_asymmetry.py --config $CM --south "$s" ${THR[@]+"${THR[@]}"}; }
c_valid() { run c_valid $PY scripts/run_validation.py --config $CM ${THR[@]+"${THR[@]}"}; }
c_pred()  { run c_pred  $PY scripts/run_prediction.py --config $CM --scan; }

# ---------------------------------------------------------------- step 2a: quadrants
q_warm()  { run q_asym_0 $PY scripts/run_asymmetry.py --config $QD --regions $Q_WARM ${THR[@]+"${THR[@]}"}; }
q_asym()  { local r; r=$(item "$1" "${Q_PERMS[@]}")
            # shellcheck disable=SC2086
            run q_asym_$(( $1 + 1 )) $PY scripts/run_asymmetry.py --config $QD --regions $r ${THR[@]+"${THR[@]}"}; }
q_pred()  { local r i=0
            for r in "$Q_WARM" "${Q_PERMS[@]}"; do
              # shellcheck disable=SC2086
              run q_pred_$i $PY scripts/run_prediction.py --config $QD --regions $r
              i=$((i + 1))
            done; }

# ---------------------------------------------------------------- step 2b: horizons
d_pred()  { run d_pred_radius   $PY scripts/run_prediction.py --config $HZ
            # shellcheck disable=SC2086
            run d_pred_diameter $PY scripts/run_prediction.py --config $HZ --disc_radius $D_DIAM; }
d_asym()  { run d_asym $PY scripts/run_asymmetry.py --config $HZ ${THR[@]+"${THR[@]}"}; }

# ---------------------------------------------------------------- figures
plots()   { run plots $PY scripts/paperII_plots.py; }

# ---------------------------------------------------------------- driver
all() {
  c_warm; q_pred; q_warm
  local i
  for i in "${!C_SOUTHS[@]}"; do c_asym "$i"; done
  c_valid; c_pred
  for i in "${!Q_PERMS[@]}"; do q_asym "$i"; done
  d_pred; d_asym
  plots
}

echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')  host: $(hostname)  step: $*" \
  >> "$LOGDIR/commands.txt"
case "${1:-list}" in
  list) echo "steps: c_warm c_asym<0..$((${#C_SOUTHS[@]}-1))> c_valid c_pred" \
             "q_warm q_asym<0..$((${#Q_PERMS[@]}-1))> q_pred d_pred d_asym plots | all" ;;
  all) all ;;
  c_warm|c_valid|c_pred|q_warm|q_pred|d_pred|d_asym|plots) "$1" ;;
  c_asym|q_asym) [[ $# -ge 2 ]] || { echo "$1 needs an index" >&2; exit 2; }; "$1" "$2" ;;
  n_items) case "$2" in c_asym) echo ${#C_SOUTHS[@]} ;; q_asym) echo ${#Q_PERMS[@]} ;; esac ;;
  *) echo "unknown step '$1' (try: list)" >&2; exit 2 ;;
esac
