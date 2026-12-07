# Revision analyses (December 2026)

This folder holds the code, registered protocol and results of the revision analyses reported in
"Check the cut before comparing detectors: crop coverage, tiling and memory-bank fitting in whole-roll fabric inspection".
It extends the Protocol 5 study in [`../study`](../study), whose code it imports.

## What is here

| Folder | Contents |
|---|---|
| `protocol/` | Revision protocol (version 6) as registered on OSF ([osf.io/3xhvj](https://osf.io/3xhvj)), its SHA-256, the freeze time stamp, the SHA-256 of every code file at the freeze, the frozen environment and the freeze snapshot. |
| `code/` | Code exactly as frozen on 2026-12-04T21:03:04Z, plus files added after the freeze that are not listed in `protocol/CODE_AT_FREEZE.sha256`. |
| `results/` | Per-unit result records and the analysis files behind every reported number: `q1` (bank refits), `q2` (bank by layout), `q3` (coreset selection), `q4` (tile size), `olp` (21 OLP fabrics), `olp_agree` (Mac and Kaggle agreement check), `tsfabrics` (Kaggle scoring of TSFabrics). |
| `analysis/` | Descriptive and exploratory analyses run on saved outputs: OLP per-fabric table and figure, compute-cost summary, tile-edge and contrast analyses. |
| `baseline_patchcore/` | Off-the-shelf anomalib 2.8.0 PatchCore check: hashed design, scripts and summaries. |
| `kaggle/` | Entry-point scripts, package checksums and notebook for the Kaggle sessions (TSFabrics scoring, OLP manifest, OLP bench, OLP prebuilt-bank check, OLP scoring). |
| `timing/`, `logs/` | Compute measurements and the analysis logs. |

Per-unit score histograms (`*.npz`, about 1 GB) are attached to the GitHub release of this revision as
`revision_score_histograms.tar.gz`; unpack it in the repository root to restore them next to the JSON records.

## Verify the freeze

```bash
cd revision
sha256sum -c protocol/REVISION_PROTOCOL.sha256   # registered protocol
sha256sum -c protocol/CODE_AT_FREEZE.sha256      # every frozen code file
```

Both checks pass on this commit. The protocol file keeps its pre-freeze header ("draft, not frozen"), because editing
it would change the registered hash; the freeze is recorded by `protocol/FREEZE_TIME.txt` and the hash files.

## Re-running

The code resolves paths relative to the original working layout, in which this folder sat next to the Protocol 5
repository and the datasets:

```
<root>/Final Package/repository/study/   (this repository's study/ folder)
<root>/Final Package/datasets/           (RAW-FABRID, AITEX, VisA; see ../README.md)
<root>/<revision folder>/                (this folder)
```

Recreate that layout (for example with symbolic links) and follow `protocol/EXECUTION.md`. Bank construction ran on an
Apple M1 (MPS, 8 GB); TSFabrics and OLP scoring ran on Kaggle (Tesla T4). Analyses read only the saved records:

```bash
python code/rev_analyze.py      # Q1 to Q4
python code/olp_analyze.py      # OLP extension
```

## Where each reported result comes from

| Result | File |
|---|---|
| Q1 bank refits | `results/q1/full/analysis_all3_2026-12-05.json` |
| Q2 bank by layout | `results/q2/full/analysis_all_2026-12-05.json` |
| Q3 coreset selection | `results/q3/full/analysis_2026-12-05.json` |
| Q4 tile size | `results/q4/full/analysis.json` |
| OLP extension | `results/olp/full/analysis.json`; per fabric `analysis/olp_descriptive/olp_per_fabric.csv` |
| Compute cost | `analysis/cost_summary/cost_summary.json` |
| Off-the-shelf PatchCore | `baseline_patchcore/rf_aitex_baseline_summary.json`, `baseline_patchcore/tsf_baseline_summary.json` |
| Tile-edge and contrast analyses | `analysis/exploratory_scope/` |
