#!/bin/bash
# Training-only feasibility checks (no test image, mask or label is read). Run from the revision folder.
# Records each stage's exit status in logs/timing_status.tsv and exits non-zero if any stage failed.
PY="../Project files/.venv/bin/python"
STATUS=logs/timing_status.tsv
echo -e "stage\texit\tstarted\tended" > "$STATUS"
fail=0
run() {
  local name="$1"; shift
  local t0; t0=$(date '+%Y-%m-%dT%H:%M:%S%z')
  echo "=== $name"
  /usr/bin/time -l "$PY" code/rev_run.py "$@" --timing
  local rc=$?
  echo -e "$name\t$rc\t$t0\t$(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$STATUS"
  [ $rc -ne 0 ] && fail=1
}
"$PY" code/rev_run.py preflight; rc=$?; echo -e "preflight\t$rc\t-\t-" >> "$STATUS"; [ $rc -ne 0 ] && fail=1
for st in "$@"; do
  case "$st" in
    q1rf) run q1_rawfabrid q1 --dataset rawfabrid ;;
    q1ai) run q1_aitex q1 --dataset aitex ;;
    q2) run q2_aitex q2 ;;
    q4ai) run q4_aitex q4 --dataset aitex --families wrn dino ;;
    q4rf) run q4_rawfabrid q4 --dataset rawfabrid --families wrn dino ;;
    q3) run q3_rawfabrid q3 ;;
    *) echo "unknown stage $st"; fail=1 ;;
  esac
done
if [ $fail -ne 0 ]; then echo "TIMING FAILED (see $STATUS)"; exit 1; fi
echo "TIMING ALL STAGES SUCCEEDED"
