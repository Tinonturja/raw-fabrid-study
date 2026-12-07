#!/bin/bash
# Protocol 10.7 (revised): every OLP bank is built on the Mac. This script builds (does not score) the banks of the
# fabrics assigned to Kaggle (code/olp_assignment.json), one fabric at a time: fetch its defect-free front-light
# images only, check them against the canonical manifest, build every fold's banks into results/olp/banks/, then delete
# the fetched PNGs. Completed folds are skipped on rerun (BANKS.sha256). Run after the freeze and before the Kaggle
# scoring sessions; then copy results/olp/banks/ to Google Drive for Kaggle (protocol/STORAGE_AND_TRANSFER.md).
#   caffeinate -i ./code/run_olp_banks_for_kaggle.sh > logs/olp_banks.log 2>&1
set -u
PY="../Project files/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
ROOT=olp_data
BANKS=results/olp/banks
STATUS=logs/scoring_status.tsv
[ -f protocol/REVISION_PROTOCOL.sha256 ] || { echo "protocol not frozen"; exit 1; }
"$PY" code/olp_tests.py > logs/olp_tests_before_banks.log 2>&1 || { echo "OLP tests failed"; exit 1; }
FABRICS=$("$PY" -c "import json; a=json.load(open('code/olp_assignment.json'))['assignment']; print(' '.join(sorted(f for f, q in a.items() if q == 'kaggle')))")
for f in $FABRICS; do
  if [ -f "$BANKS/.fabric_${f}_done" ]; then echo "skip $f"; continue; fi
  /usr/bin/python3 code/olp_fetch.py "$ROOT" --fabrics "$f" --normal-only || { echo "fetch failed for $f"; exit 1; }
  (cd "$ROOT" && grep "  $f/" FILES.sha256 | while read -r h p; do grep -q "^$h  $p\$" ../code/olp_frontlight_manifest.sha256 || { echo "not canonical: $p"; exit 1; }; done) || { echo "canonical manifest check failed for $f"; exit 1; }
  t0=$(date '+%Y-%m-%dT%H:%M:%S%z')
  /usr/bin/time -l "$PY" code/olp_run.py --root "$ROOT" --fabrics "$f" --manifest code/olp_frontlight_manifest.sha256 --build-banks "$BANKS"
  rc=$?
  echo -e "banks\tolp_$f\t$rc\t$t0\t$(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$STATUS"
  [ $rc -ne 0 ] && { echo "bank build failed for $f with status $rc"; exit 1; }
  touch "$BANKS/.fabric_${f}_done"
  find "$ROOT/$f" -name '*_fl*.png' -delete          # the fetched images only; dataset.json and banks stay
done
echo "ALL KAGGLE-FABRIC BANKS BUILT"
