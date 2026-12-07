# Private Kaggle package: TSFabrics revision, part A (input identity check)

Part A scores nothing. It re-derives the Protocol 5 TSFabrics test subsets with the frozen selection code, compares image
IDs, labels, frame sizes and defect-pixel counts with the historical per-image records, and writes the SHA-256 of every
frame and mask the revision would read (test frames, their masks, and the bank-reference frames of both bank regimes).
It exits with status 0 only if all seven clusters reproduce the historical records; otherwise it writes the report and
exits with status 3. Parts B and C (scoring) refuse to run until the revision protocol is frozen and part A has passed.

## Contents (upload all ten files)

| File | Origin |
|---|---|
| `p5_core.py`, `p5_models.py`, `p5_run.py`, `p5_tsfabrics_run.py`, `p5_e2_bank_layout.py` | frozen Protocol 5 code, repository commit 4688a36 (unchanged) |
| `rev_core.py`, `rev_run.py`, `kaggle_tsfabrics_rev.py` | revision code |
| `tsfabrics_historical_records.json` | IDs, defect flag, size and defect-pixel count of every historical test frame, from the archived Protocol 5 output records (SHA-256 e1232830...) |
| `PACKAGE.sha256` | checksum manifest: SHA-256 of the nine files above. It must be uploaded; the notebook refuses to run without it |

Do not upload `README_KAGGLE.md` or any `__pycache__` folder. Regenerate `PACKAGE.sha256` (and re-upload everything)
whenever a revision file changes:
`shasum -a 256 p5_*.py rev_*.py kaggle_tsfabrics_rev.py tsfabrics_historical_records.json > PACKAGE.sha256`

## Steps (author)

1. Kaggle → Datasets → New Dataset → upload the ten files → visibility **Private** → name `raw-fabrid-revision-code`.
2. Kaggle → Code → New Notebook. Add inputs: `tinonturjamajumder/fabric-defect-dataset` (version 1) and the new private
   dataset. Accelerator: none. Internet: off.
3. One cell, exactly:

```python
import glob, os, shutil, subprocess, sys
hits = glob.glob('/kaggle/input/**/PACKAGE.sha256', recursive=True)
assert len(hits) == 1, f'expected exactly one PACKAGE.sha256, found {hits}'
src, dst = os.path.dirname(hits[0]), '/kaggle/working/code'
shutil.copytree(src, dst, dirs_exist_ok=True)
listed = {line.split()[1] for line in open(os.path.join(dst, 'PACKAGE.sha256')) if line.strip()}
extra = {f for f in os.listdir(dst) if f.endswith(('.py', '.json'))} - listed
assert len(listed) == 9 and not extra, f'manifest lists {sorted(listed)}; unlisted code/data files {sorted(extra)}'
subprocess.run(['sha256sum', '--check', '--strict', 'PACKAGE.sha256'], cwd=dst, check=True)
subprocess.run([sys.executable, '-u', 'kaggle_tsfabrics_rev.py', 'A',
                '--records', 'tsfabrics_historical_records.json'], cwd=dst, check=True)
print('PART A PASSED')
```

   `check=True` makes the cell fail if the checksum check fails or part A exits with any non-zero status; the output is
   not captured, so the full log appears in the notebook output.
4. Save Version → "Save & Run All (Commit)". A passing run ends with `PART A PASSED`. A failing run shows
   `CalledProcessError` with the exit status (3 = records differ; see the log lines above it).
5. In either case download `/kaggle/working/revision_tsfabrics/A_identity.json` from the Output tab and place it in
   `30 - Revision Dec 2026/results/tsfabrics/`. Any difference is reported as found; it is not corrected.

Tested locally on a synthetic TSFabrics tree (`code/test_kaggle_part_a.py`): part A reports mismatching IDs and exits
with status 3; part B refuses without the frozen protocol; part C refuses when part A has not passed.
For parts B and C (after the freeze), the frozen `REVISION_PROTOCOL.md` and `REVISION_PROTOCOL.sha256` are added to the
dataset as a new version. They are not added to `PACKAGE.sha256` (the scripts check the protocol against its own
digest), so the cell above needs no change; the protocol hash is then recorded in every output.
