#!/usr/bin/env bash
# =====================================================================================
# run_paper1.sh -- reproduce every figure, table and quoted number of paper 1
# =====================================================================================
# Everything comes from ONE config (configs/paper.toml): TT, NaMaster, naive mask H6+V6,
# apod 1, blend 3, independent phases, isotropic covariance from independent sims.
#
#   bash scripts/run_paper1.sh                      # rerun the analysis on the cached sims
#   FRESH=1 bash scripts/run_paper1.sh              # move results + cached sims aside and
#                                                   # regenerate everything (~2 days, 80 thr)
#   STAGES="prediction plots tables" bash scripts/run_paper1.sh     # only some stages
#   PAPER_DIR=~/papers/hemicosmo1 bash scripts/run_paper1.sh        # also copy figures and
#                                                                   # tables into the paper
#   SOUTHS="74H0 62H0" STAGES=asym bash scripts/run_paper1.sh        # only some cosmologies
#   NTHREADS=56 ...           # sim workers (default: [sims] n_threads of the config)
#   RUN_ID=...                # name of the log folder (several SLURM jobs share one)
# On a SLURM cluster: scripts/slurm/submit_paper1.sh (one job per stage / cosmology).
# Stages (in order): validation asym prediction plots tables
#   validation  run_validation.py            -> fig2, fig3 (null test, deficit)
#   asym        run_asymmetry.py, one per cosmology of [prediction] scan
#                                            -> figs 4-8, tab_c, tab_scan
#   prediction  run_prediction.py --scan, simulated and Gaussian covariance
#                                            -> figs 7-9, tab_fisher
#   plots       make_paper_plots.py          -> paper_plots/fig*.pdf
#   tables      make_paper_tables.py         -> paper_plots/tables/*.tex, numbers.txt
#
# Without FRESH the simulated bandpowers in cache/ are reused (they do not depend on the
# analysis code) and every fit, test and prediction is recomputed with the current code.
# With FRESH=1 the sims are regenerated too; nothing is deleted: the old files go to
# old/<date>/ so they can be compared with the new ones.
# =====================================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="${CONFIG:-configs/paper.toml}"
FRESH="${FRESH:-0}"
STAGES="${STAGES:-validation asym prediction plots tables}"
PY="${PY:-python -u}"
PLOT_ARGS="${PLOT_ARGS:---fig4_lim 5 --fig5_xlim 10 --fig5_ylim 3}"
STAMP="${RUN_ID:-$(date +%Y%m%d_%H%M)}"
LOGDIR="results/logs/paper1_${STAMP}"
mkdir -p "$LOGDIR"

cfg() {   # cfg <section> <key>: a value of the TOML config (lists joined by spaces)
  $PY - "$CONFIG" "$1" "$2" <<'EOF'
import sys, tomllib
v = tomllib.load(open(sys.argv[1], "rb"))[sys.argv[2]][sys.argv[3]]
print(" ".join(map(str, v)) if isinstance(v, list) else v)
EOF
}
RESULTS="$(cfg paths results_dir)"
CACHE="$(cfg paths cache_dir)"
SOUTHS="${SOUTHS:-$(cfg prediction scan)}"
THR=()
[[ -n "${NTHREADS:-}" ]] && THR=(--n_threads "$NTHREADS")
want() { [[ " $STAGES " == *" $1 "* ]]; }
run() {   # run <log name> <command...>: log to file and screen, stop on error
  local log="$LOGDIR/$1.log"; shift
  echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGDIR/commands.txt"
  "$@" 2>&1 | tee "$log"
}

echo "paper 1 rerun: config $CONFIG, stages [$STAGES], FRESH=$FRESH, logs in $LOGDIR"
echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')  host: $(hostname)" >> "$LOGDIR/commands.txt"

# ---------------------------------------------------------------- FRESH: move aside
if [[ "$FRESH" == "1" ]]; then
  OLD="old/$STAMP"; mkdir -p "$OLD/results" "$OLD/cache"
  echo "FRESH=1: moving previous results and simulations to $OLD/"
  shopt -s nullglob
  for f in "$RESULTS"/validation "$RESULTS"/fiducial_* "$RESULTS"/prediction/*fiducial_*; do
    mv "$f" "$OLD/results/"
  done
  for f in "$CACHE"/sims_*.npz "$CACHE"/paper_fig1_*.npz; do mv "$f" "$OLD/cache/"; done
  shopt -u nullglob
fi

# ---------------------------------------------------------------- stages
if want validation; then
  run validation $PY scripts/run_validation.py --config "$CONFIG" ${THR[@]+"${THR[@]}"}
fi

if want asym; then
  for S in $SOUTHS; do
    run "asym_$S" $PY scripts/run_asymmetry.py --config "$CONFIG" --south "$S" ${THR[@]+"${THR[@]}"}
  done
fi

if want prediction; then
  run predscan_config   $PY scripts/run_prediction.py --config "$CONFIG" --scan
  run predscan_gaussian $PY scripts/run_prediction.py --config "$CONFIG" --scan --covariance gaussian
fi

if want plots; then
  run plots $PY scripts/make_paper_plots.py --config "$CONFIG" --strict $PLOT_ARGS
fi

if want tables; then
  run tables $PY scripts/make_paper_tables.py --config "$CONFIG"
fi

# ---------------------------------------------------------------- copy into the paper
if [[ -n "${PAPER_DIR:-}" ]]; then
  mkdir -p "$PAPER_DIR/Figures" "$PAPER_DIR/tables"
  cp paper_plots/fig*.pdf "$PAPER_DIR/Figures/"
  cp paper_plots/tables/*.tex paper_plots/tables/numbers.txt "$PAPER_DIR/tables/"
  echo "copied figures and tables to $PAPER_DIR"
fi

echo
echo "done. Check:"
echo "  paper_plots/manifest.txt          inputs of every figure (dates)"
echo "  paper_plots/tables/numbers.txt    every number quoted in the text"
echo "  $LOGDIR/                          one log per step"
