#!/usr/bin/env bash
# EXP-1: Q4_K field/bit sensitivity map.   usage:  bash exp1_sensitivity/run.sh <profile> [K]      (K default 30; use 20 for headline)
#
#   profile   what                                                         flips     time on i7-9750H (6c/12t)
#   smoke     one cell per field class, K=1  (checks the pipeline)          11        ~3 min
#   standard  balanced design, 48 (field,bit) cells x K (default 30)        ~1,470    ~2.5 h  (K=10: ~45 min)
#   headline  literal factorial (every location) for ONLY the cells that     840     ~2.5 h   (K=20; measured)
#             stage 1 showed matter: d,dmin bits 12-14  -> where does a loud flip land?
#   full      protocol's literal factorial: 48 cells x 7 locations x K      ~10,100   ~20-25 h (K=30; estimate, not run)
#   analyze   (re)make tables + figures from whatever rows exist
#
# Resumable and incremental: re-running the same profile skips finished flips; raising K only adds the new draws.
# Tunables:  WORKERS (default 3) x THREADS (default 4) llama.cpp processes;  MAX_MINUTES to stop launching new flips after N minutes.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
profile="${1:-smoke}"
K="${2:-30}"
R=exp1_sensitivity/results
WORKERS="${WORKERS:-3}"; THREADS="${THREADS:-4}"; MAXMIN="${MAX_MINUTES:-0}"

case "$profile" in
  smoke)
    $PY exp1_sensitivity/plan.py --design balanced --k 1 --control-k 1 --bits 'd:14,0;dmin:14;sc:5;m:5;qs:3' --out $R/plan_smoke.csv ;;
  standard)
    $PY exp1_sensitivity/plan.py --design balanced --k "$K" --control-k 5 --out $R/plan_standard.csv ;;
  headline)
    $PY exp1_sensitivity/plan.py --design full --k "$K" --fields d,dmin --bits 'd:12,13,14;dmin:12,13,14' --out $R/plan_headline.csv ;;
  full)
    $PY exp1_sensitivity/plan.py --design full --k "$K" --control-k 5 --out $R/plan_full.csv ;;
  analyze) ;;
  *) echo "unknown profile $profile"; exit 2 ;;
esac

if [ "$profile" != "analyze" ]; then
  $PY exp1_sensitivity/run.py --plan $R/plan_$profile.csv --name "$profile" --workers "$WORKERS" --threads "$THREADS" --max-minutes "$MAXMIN"
fi
$PY exp1_sensitivity/analyze.py --name "${profile/analyze/standard}"
