#!/bin/bash
# Training-only feasibility checks (no test image, mask or label is read). Run from the revision folder.
PY="../Project files/.venv/bin/python"
set -x
for cmd in "q1 --dataset rawfabrid" "q1 --dataset aitex" "q2" "q4 --dataset aitex --families wrn dino" "q4 --dataset rawfabrid --families wrn dino" "q3"; do
  /usr/bin/time -l "$PY" code/rev_run.py $cmd --timing
done
echo TIMING ALL DONE
