#!/bin/bash
# OLP full run on the Mac for the fabrics assigned to the Mac (code/olp_assignment.json), one fabric at a time, for a
# disk that cannot hold all of them (about 12 GB free on
# 1 Dec 2026; the largest eligible fabric needs about 2.8 GB). For each fabric: fetch its front-light images,
# check them against FILES.sha256, run all its leave-one-scan-out folds, and then delete that fabric's PNGs (they can
# be fetched again; the outputs record every image hash). Completed fabrics are skipped on rerun. Run from the
# revision folder after the freeze:  caffeinate -i ./code/run_olp_by_fabric.sh > logs/olp_by_fabric.log 2>&1
set -u
PY="../Project files/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
ROOT=olp_data
STATUS=logs/scoring_status.tsv
[ -f protocol/REVISION_PROTOCOL.sha256 ] || { echo "protocol not frozen"; exit 1; }
"$PY" code/olp_tests.py > logs/olp_tests_before_full.log 2>&1 || { echo "OLP tests failed"; exit 1; }
FABRICS=$("$PY" -c "import json; a=json.load(open('code/olp_assignment.json'))['assignment']; print(' '.join(sorted(f for f, q in a.items() if q == 'mac')))")
for f in $FABRICS; do
  if [ -f "results/olp/full/.fabric_${f}_done" ]; then echo "skip $f"; continue; fi
  /usr/bin/python3 code/olp_fetch.py "$ROOT" --fabrics "$f" || { echo "fetch failed for $f"; exit 1; }
  (cd "$ROOT" && grep "  $f/" ../code/olp_frontlight_manifest.sha256 | shasum -a 256 -c --quiet -) || { echo "canonical manifest check failed for $f"; exit 1; }
  t0=$(date '+%Y-%m-%dT%H:%M:%S%z')
  /usr/bin/time -l "$PY" code/olp_run.py --root "$ROOT" --fabrics "$f" --manifest code/olp_frontlight_manifest.sha256
  rc=$?
  echo -e "full\tolp_$f\t$rc\t$t0\t$(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$STATUS"
  [ $rc -ne 0 ] && { echo "OLP run failed for $f with status $rc"; exit 1; }
  touch "results/olp/full/.fabric_${f}_done"
  find "$ROOT/$f" -name '*_fl*.png' -delete          # the fetched images only; dataset.json and outputs stay
done
echo "ALL OLP FABRICS SUCCEEDED"
