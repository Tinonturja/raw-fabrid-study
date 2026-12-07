#!/bin/bash
# Scoring runs of the frozen revision protocol (Mac). Run from the revision folder, after the freeze.
#   code/run_scoring.sh smoke [STAGE...] smoke tests (--limit 2, one unit: Rollo1A, AITEX, Textile_8) of the given stages
#                                        (default: all six revision stages); outputs in */smoke/, never analysed
#   code/run_scoring.sh full STAGE...    full runs; stages: q1rf q1ai q2 q3 q4ai q4rf olp
# Each stage's exit status goes to logs/scoring_status.tsv; the script stops at the first failure (exit 1).
# The OLP stage needs OLP_ROOT (default olp_data) with the fetched front-light images.
set -u
PY="../Project files/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
OLP_ROOT="${OLP_ROOT:-olp_data}"
MODE="${1:-}"; shift || true
case "$MODE" in smoke|full) ;; *) echo "usage: code/run_scoring.sh smoke|full STAGE..."; exit 1 ;; esac
STATUS=logs/scoring_status.tsv
[ -f "$STATUS" ] || echo -e "mode\tstage\texit\tstarted\tended" > "$STATUS"
[ -f protocol/REVISION_PROTOCOL.sha256 ] || { echo "protocol not frozen"; exit 1; }
"$PY" code/rev_tests.py > logs/tests_before_${MODE}.log 2>&1 || { echo "tests failed (logs/tests_before_${MODE}.log)"; exit 1; }
"$PY" code/rev_run.py preflight || { echo "preflight failed"; exit 1; }
EXTRA=""; [ "$MODE" = smoke ] && EXTRA="--limit 2"
[ "$MODE" = smoke ] && [ $# -eq 0 ] && set -- q1rf q1ai q2 q3 q4ai q4rf
RFU=""; OLPF=""
[ "$MODE" = smoke ] && { RFU="--units Rollo1A"; OLPF="--fabrics Textile_8"; }
run() {
  local name="$1"; shift
  local t0; t0=$(date '+%Y-%m-%dT%H:%M:%S%z')
  echo "=== $MODE $name $t0"
  /usr/bin/time -l "$@" $EXTRA
  local rc=$?
  echo -e "$MODE\t$name\t$rc\t$t0\t$(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$STATUS"
  if [ $rc -ne 0 ]; then echo "STAGE $name FAILED with status $rc"; exit 1; fi
}
for st in "$@"; do
  case "$st" in
    q1rf) run q1_rawfabrid "$PY" code/rev_run.py q1 --dataset rawfabrid $RFU ;;
    q1ai) run q1_aitex "$PY" code/rev_run.py q1 --dataset aitex ;;
    q2)   run q2_aitex "$PY" code/rev_run.py q2 ;;
    q3)   run q3_rawfabrid "$PY" code/rev_run.py q3 $RFU ;;
    q4ai) run q4_aitex "$PY" code/rev_run.py q4 --dataset aitex --families wrn dino ;;
    q4rf) run q4_rawfabrid "$PY" code/rev_run.py q4 --dataset rawfabrid --families wrn dino $RFU ;;
    olp)  [ "$MODE" = smoke ] || { echo "full OLP runs use code/run_olp_by_fabric.sh (Mac fabrics only)"; exit 1; }
          run olp "$PY" code/olp_run.py --root "$OLP_ROOT" --manifest code/olp_frontlight_manifest.sha256 $OLPF ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
echo "ALL $MODE STAGES SUCCEEDED: $*"
