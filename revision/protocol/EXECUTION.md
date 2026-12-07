# Execution instructions for the revision protocol (version 5)

All commands run in Terminal from the revision folder:

```bash
cd "$HOME/Documents/RAW-FABRID Research/30 - Revision Dec 2026"
PY="../Project files/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
```

Before every long run: quit the Linux VM and other large applications (peak memory footprint reached 6.6 GB of 8 GB
during Q1 timing), keep the Mac on power, and do not edit any file in `code/` until the run has finished (outputs are
refused if code changes during a run). Original results, the manuscript and the published records are not touched by
any step below; all outputs go to `results/`, `logs/` and `olp_data/`.

## Step 1. Kaggle part A (before the freeze; scores nothing)

Follow `kaggle_package_tsfabrics/README_KAGGLE.md` (upload the ten files including `PACKAGE.sha256`; run the single
cell; it fails visibly on any checksum or part-A failure). Save `A_identity.json` to `results/tsfabrics/`. Write the
outcome into protocol section 3 ("Part A outcome"). If part A failed, decide there whether TSFabrics is dropped or the
protocol and code are amended (section 3); do not freeze until that sentence is written.

## Step 1b. OLP canonical manifest (Kaggle CPU session; no model, no scoring; before the freeze)

Done 1 December 2026. Package `kaggle_package_olp_manifest/` (`PACKAGE.sha256` SHA-256 47ad9d7a...), passed to Kaggle as
`kaggle_notebooks/olp_manifest_package.tar.gz` (SHA-256 43cc952f...) through a Google Drive link; notebook
`olp-frontlight-manifest` (Accelerator None, Internet on), version 376779716, ran in 271 s and wrote 5,453 lines.
`code/olp_frontlight_manifest.sha256` has SHA-256 5136ee1f...; the Mac's 15 earlier images match it.

## Step 1c. Fit count and platform assignment (Mac)

```bash
"$PY" code/olp_assign.py      # writes code/olp_assignment.json; stops if olp_core.OLP_FITS disagrees
```

Done 1 December 2026 (version 6 rule, banks on the Mac): 3 fits; all 21 fabrics scored on Kaggle (about 10.6 h); the
Mac builds all 231 banks (about 12.7 h conservative). `code/olp_assignment.json` SHA-256 9e7676f4....

## Step 1d. Agreement check with Mac-built banks (training images only; before the freeze)

Mac builds the timing fold's banks, Kaggle and the Mac both score the same 15 training images with them:

```bash
"$PY" code/olp_run.py --root olp_data --fabrics Textile_8 --timing --build-banks results/olp_agree/banks_t8
"$PY" code/olp_run.py --root olp_data --fabrics Textile_8 --timing --dump --banks results/olp_agree/banks_t8 --out results/olp_agree/mac_prebuilt
```

Kaggle (GPU T4, Internet on): a package with the code, `olp_members_subset.tsv`, `olp_annotations/Textile_8/`,
`mac_files.sha256` and `banks/` (the folder above), hash-checked in the cell, running `kaggle_olp_prebuilt_check.py`.
Download `olp_prebuilt/timing/` into `results/olp_agree/kaggle_prebuilt/timing/`, then:

```bash
"$PY" code/olp_agree.py results/olp_agree/mac_prebuilt/timing results/olp_agree/kaggle_prebuilt/timing --out results/olp_agree/agreement_prebuilt.json
```

Acceptance in protocol 12.2. Write the outcome into 12.2.

## Step 2. Settle the remaining pre-freeze entries

- Section 6 and 10.7 entries are filled from `timing/TIMING_REPORT.md` (done on 1 Dec 2026 unless a timing is rerun).
- Check that `olp_core.OLP_FITS` and `rev_core.Q4_FITS` match the protocol text.
- Run the tests; all must pass:

```bash
"$PY" code/rev_tests.py --torch > logs/tests_prefreeze.log 2>&1; echo "exit $?"
"$PY" code/olp_tests.py >> logs/tests_prefreeze.log 2>&1; echo "exit $?"
"$PY" code/test_kaggle_part_a.py >> logs/tests_prefreeze.log 2>&1; echo "exit $?"
```

## Step 3. OSF registration (author)

Register `protocol/REVISION_PROTOCOL.md` exactly as it stands (no edits after this point). Note the registration time.

## Step 4. Freeze

```bash
shasum -a 256 protocol/REVISION_PROTOCOL.md | tee protocol/REVISION_PROTOCOL.sha256
shasum -a 256 code/*.py code/*.sh > protocol/CODE_AT_FREEZE.sha256
date -u '+%Y-%m-%dT%H:%M:%SZ' > protocol/FREEZE_TIME.txt
```

From here on, `rev_run.py` and `olp_run.py` accept non-timing runs, and every output records the protocol hash.

## Step 5. Smoke tests (score a few test images; outputs never analysed)

```bash
caffeinate -i ./code/run_scoring.sh smoke > logs/smoke.log 2>&1; echo "exit $?"
```

Default stages: q1rf q1ai q2 q3 q4ai q4rf, each on one unit (Rollo1A / AITEX) with `--limit 2`. Expected last line:
`ALL smoke STAGES SUCCEEDED`. On failure, read `logs/smoke.log` and `logs/scoring_status.tsv`; fix nothing in the
code without a dated protocol amendment.

## Step 6. Full Mac runs (about 26 h measured; can be split across nights)

```bash
caffeinate -i ./code/run_scoring.sh full q1rf q1ai q2 > logs/full_1.log 2>&1; echo "exit $?"
caffeinate -i ./code/run_scoring.sh full q3 q4ai > logs/full_2.log 2>&1; echo "exit $?"
caffeinate -i ./code/run_scoring.sh full q4rf > logs/full_3.log 2>&1; echo "exit $?"
```

Each run resumes at unit boundaries if interrupted (rerun the same command). A unit that fails for memory is rerun once
alone (`"$PY" code/rev_run.py q4 --dataset rawfabrid --families wrn dino --units Rollo4A`); a second failure is
recorded as blocked (section 7).

## Step 7. OLP: banks on the Mac, scoring on Kaggle (protocol 10.7)

Mac, first (before or alongside step 6; about 12.7 h): build every bank, one fabric at a time (fetch the fabric's
defect-free images, check them against the canonical manifest, build, delete the PNGs):

```bash
/usr/bin/python3 code/olp_fetch.py olp_data --fabrics Textile_8 > logs/olp_fetch_smoke.log 2>&1; echo "exit $?"
caffeinate -i ./code/run_olp_banks_for_kaggle.sh > logs/olp_banks.log 2>&1; echo "exit $?"
```

After each fabric (its `.fabric_<name>_done` marker in `results/olp/banks/`), copy that fabric's `.pt` files and the
current `BANKS.sha256` to Google Drive (`protocol/STORAGE_AND_TRANSFER.md`).

Kaggle (GPU T4, Internet on): a private notebook whose cell unpacks the frozen package (code, protocol and its digest,
canonical manifest, assignment, members list, annotations; package hash checked), downloads the banks of the session's
fabrics from Drive to `/kaggle/tmp/olp_banks` (each file checked against `BANKS.sha256`), and runs, with `check=True`,
`kaggle_olp_run.py --banks /kaggle/tmp/olp_banks --fabrics <the fabrics for this session>`. In the first session,
run the OLP smoke stage on one fabric's Mac-built banks before the full run (`olp_run.py --limit 2 --banks ...`;
outputs never analysed). Plan sessions of at most 11 h from
the per-fabric hours in `code/olp_assignment.json` (all 21 fabrics fit in one or two sessions). To continue in a new
session, add the previous version's output as an input and pass `--resume /kaggle/input/<that output>/results/olp`.
After each session, download `results/olp/full/` into the Mac's `results/olp/full/` and back it up to Google Drive.

## Step 8. Kaggle parts B and C (TSFabrics)

Add `protocol/REVISION_PROTOCOL.md` and `protocol/REVISION_PROTOCOL.sha256` to the private Kaggle dataset as a new
version (the code files and `PACKAGE.sha256` unchanged). New notebook with GPU, same inputs, cell as in
`README_KAGGLE.md` but ending with these two commands instead of part A (part A's output must be present in
`/kaggle/working/revision_tsfabrics/`; run part A first in the same session):

```python
subprocess.run([sys.executable, '-u', 'kaggle_tsfabrics_rev.py', 'A', '--records', 'tsfabrics_historical_records.json'], cwd=dst, check=True)
subprocess.run([sys.executable, '-u', 'kaggle_tsfabrics_rev.py', 'C'], cwd=dst, check=True)
subprocess.run([sys.executable, '-u', 'kaggle_tsfabrics_rev.py', 'B'], cwd=dst, check=True)
```

If a session ends before both parts finish, start a new version with the previous version's output added as an
input, and copy its `revision_tsfabrics/` folder to `/kaggle/working/` before the commands (for example
`shutil.copytree(prev, '/kaggle/working/revision_tsfabrics', dirs_exist_ok=True)`); completed clusters are then
validated and skipped. TSFabrics compute was not timed; a cluster that cannot finish is recorded as blocked. Download
`/kaggle/working/revision_tsfabrics/C_full/` and `B_full/` into `results/tsfabrics/`.

## Step 9. Analysis (no images needed)

```bash
"$PY" code/rev_analyze.py q1 --tsf-c results/tsfabrics/C_full > logs/analysis_q1.log 2>&1; echo "exit $?"
"$PY" code/rev_analyze.py q2 --tsf-b results/tsfabrics/B_full > logs/analysis_q2.log 2>&1; echo "exit $?"
"$PY" code/rev_analyze.py q3 > logs/analysis_q3.log 2>&1; echo "exit $?"
"$PY" code/rev_analyze.py q4 > logs/analysis_q4.log 2>&1; echo "exit $?"
"$PY" code/olp_analyze.py --root audit/olp/files > logs/analysis_olp.log 2>&1; echo "exit $?"
```

Exit status 2 means validation failed and nothing was computed; the reasons are in each folder's
`inventory_check.json`. Results: `results/<question>/full/analysis.json`, `results/olp/full/analysis.json`.
Q1 is read by protocol section 8 only; OLP is reported separately (section 10).
