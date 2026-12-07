#!/bin/bash
# Q4 memory and time check with the three fits of section 6 (training images only; RAW-FABRID, the largest frames).
# Records the exit status of each family in logs/q4_memcheck_status.tsv. Run from the revision folder.
PY="../Project files/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
: > logs/q4_memcheck_status.tsv
for fam in wrn dino; do
  /usr/bin/time -l "$PY" code/rev_run.py q4 --dataset rawfabrid --families $fam --timing
  st=$?
  printf '%s\t%s\t%s\n' "q4_rawfabrid_$fam" "$st" "$(date +%H:%M:%S)" >> logs/q4_memcheck_status.tsv
  [ $st -ne 0 ] && { echo "FAILED $fam status $st"; exit $st; }
done
echo Q4 MEMCHECK DONE
