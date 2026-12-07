# Hidden evaluation choices in high-resolution anomaly localization: crop coverage, tiling and memory banks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24459807.svg)](https://doi.org/10.5281/zenodo.24459807)

Code, frozen protocols, dataset manifests and numerical results for a study of how the way a benchmark crops and tiles
high-resolution images, and what a detector's memory bank is fitted on, change anomaly-localization scores.
Maintained by Tinon Turja Majumder (United International University, Bangladesh). The accompanying manuscript is
in preparation; this repository holds everything needed to check its numbers, but not the manuscript text.

**Data archive:** every per-image score histogram behind the reported intervals is in release
[v1.0.1](https://github.com/Tinonturja/raw-fabrid-study/releases/tag/v1.0.1) (four zip files and a SHA-256 list; the zip names keep their original v1.0.0 label).
The code, protocols and analysis files are archived on Zenodo (the zip files above are attached to the GitHub release only):
[doi:10.5281/zenodo.24459807](https://doi.org/10.5281/zenodo.24459807) always resolves to the latest version, and the Zenodo page lists each version's own DOI.
See [Checking the numbers without images](#checking-the-numbers-without-images).

## Main findings

| Question | Result |
|---|---|
| Do RAW-FABRID's released, defect-centred crops cover the marked defects? | No: 7.39% of marked defect pixels lie outside every released crop. |
| Does that missing coverage matter? | Restoring it raised mean whole-frame pixel AP by 0.022 to 0.032 for three PatchCore-style detectors, with a gain on every held-out roll, more than a control that added equally many windows without new coverage. |
| Does tiled prediction score differently from native full-frame prediction? (pre-registered, Protocol 5) | For the primary WRN-50 PatchCore-style detector, tiling lowered pixel AP on RAW-FABRID (−0.028, roll interval −0.042 to −0.019), VisA (−0.027, −0.031 to −0.023) and TSFabrics (−0.011, −0.020 to −0.001); AITEX showed no material difference (−0.0003). The pre-registered rule was met. |
| Does it change which detector looks better? | A DINOv2 token kNN detector gained about 0.2 AP from tiling and overtook the primary detector on RAW-FABRID under the Protocol 5 banks. |
| What does the memory bank do? (exploratory E1 and E2) | In a paired 2 × 2 (E2), fitting the DINOv2 bank on whole frames instead of 256-pixel tiles raised native-frame AP by 0.131 on RAW-FABRID (7/7 rolls) and 0.223 on VisA (10/12 categories); with banks matched to the layout, DINOv2 led on RAW-FABRID under both layouts. E2 does not separate image context from token position or padding. |
| What does patch-level reporting do? | Under the widely reused AITEX blind-grid protocol, 53% of patches labelled "defect" contain less than 1% defect. |

Every number above is reproduced by the code here from the files in the data archive. E1 and E2 were designed
after the Protocol 5 results and are exploratory; each design was fingerprinted before its first score.

## Revision analyses (December 2026)

A second protocol, registered on OSF ([osf.io/3xhvj](https://osf.io/3xhvj)) and frozen with its code before any full run,
adds bank refits (Q1), bank-by-layout (Q2), coreset selection (Q3), tile size (Q4) and 21 OLP fabric categories.
Code, protocol, results and analyses are in [`revision/`](revision); its [README](revision/README.md) explains how to
check the freeze hashes and where each reported number comes from.

| Question | Result |
|---|---|
| Is the RAW-FABRID tiling loss stable when every bank is rebuilt five times? (registered reading rule, Q1) | Yes: −0.024 (−0.035 to −0.016), negative on all seven rolls. The TSFabrics result was not stable (−0.008, interval including zero). |
| Does the loss depend on tile size? (Q4) | With a fixed bank, −0.050, −0.024 and −0.010 at 128, 256 and 512 pixels, each negative on all seven rolls. |
| Do complete pipelines, each with its own bank, differ? (Q4) | Every 95% interval on RAW-FABRID included zero; the sign depended on how the full-frame bank was built. |
| Does the loss appear on other fabrics? (OLP, pre-registered exploratory) | −0.011 on average over 21 fabrics (−0.0165 to +0.0003), negative on 17. |

## Repository layout

| Path | What it holds |
|---|---|
| [`study/`](study) | **The study reported in the manuscript.** Protocols 1 to 5, the follow-up designs E1 and E2, code, manifests, logs and analysis files. Start here. |
| [`study/PROTOCOL_5.md`](study/PROTOCOL_5.md), [`PROTOCOL_5_AMENDMENT_1.md`](study/PROTOCOL_5_AMENDMENT_1.md), [`PROTOCOL_5_IMPLEMENTATION.md`](study/PROTOCOL_5_IMPLEMENTATION.md) | The frozen four-dataset protocol, its amendment and implementation log, each with a `.sha256` fingerprint (see the run log for one administrative wording change in the public copy of the implementation log). |
| [`study/PROTOCOL_5_RUNLOG.md`](study/PROTOCOL_5_RUNLOG.md) | Dated record of every run, deviation, correction and re-analysis after the protocol was frozen. |
| [`study/P5_EXPLORATORY_DINO_INPUT_SIZE.md`](study/P5_EXPLORATORY_DINO_INPUT_SIZE.md), [`P5_EXPLORATORY_E2_BANK_LAYOUT.md`](study/P5_EXPLORATORY_E2_BANK_LAYOUT.md) | Designs and reading rules of E1 and E2, fingerprinted before scoring. |
| [`study/code/`](study/code) | Runners, analysis, tests and figure scripts (listed below). |
| [`study/manifests/`](study/manifests) | Cohort manifests with a SHA-256 for every image and mask (RAW-FABRID, AITEX, VisA, MVTec AD 2 Fabric) and the TSFabrics run-output hashes. |
| [`study/results*/`](study) | Analysis files (`analysis.json`) for every protocol. Per-image histograms and records are in the data archive. |
| [`study/figures/`](study/figures) | Figures (PNG at 600 dpi and vector PDF), all generated by the figure scripts. |
| [`revision/`](revision) | Revision analyses (December 2026): registered protocol, code frozen before the runs, Kaggle entry points, results and analyses. |
| [`earlier_study/`](earlier_study) | The earlier RAW-FABRID crop-placement study that motivated this work (global and spatial baselines, unseen-roll holdout, AITEX and FabriD external tests, budgeted rescanning). See [Earlier study](#earlier-study). |

### Main code (`study/code/`)

| File | Purpose |
|---|---|
| `p5_core.py` | Layouts, max fusion, histogram AP, bootstraps (roll, cluster, macro), sign-flip test, seeds |
| `p5_models.py` | Frozen WRN-50 and DINOv2 ViT-S/14 feature extractors and the three scoring rules |
| `p5_run.py` | Protocol 5 runner for AITEX, VisA, RAW-FABRID and MVTec AD 2 Fabric |
| `p5_tsfabrics_run.py`, `p5_tsfabrics_gate.py` | TSFabrics runner and cluster gate (run on Kaggle from a pinned commit) |
| `p5_analyze.py` | Protocol 5 analysis from saved histograms |
| `p5_e1_dino_size.py`, `p5_e2_bank_layout.py`, `e2_rankings.py` | Follow-up analyses E1 and E2 (runner and `--analyze`) |
| `p5_fragmentation.py`, `cut_audit.py`, `cut_audit_visa.py`, `p5_cut_audit_aitex.py` | Label-only audits: coverage, slivers, split regions |
| `strong_patchcore.py`, `coverage_control*.py`, `labelfree_scan.py`, `analyze*.py` | Protocols 1 to 4 (RAW-FABRID coverage, controls, label-free second pass) |
| `*_manifest.py` | Build the dataset manifests |
| `tests_p5.py`, `test_audit_fixes.py` | Tests of layouts, fusion, metrics and the statistics |
| `make_data_bundle.py`, `compare_analysis.py` | Build the release archive; compare analysis files field by field |
| `fig_*.py`, `figstyle.py` | All figures |

## Datasets

No images are redistributed. Obtain them from their custodians under their licences:

| Dataset | Role | Source and licence |
|---|---|---|
| RAW-FABRID v1 | Coverage case study; primary | [Mendeley Data](https://data.mendeley.com/datasets/db6g85xsyg/1), CC BY 4.0 |
| AITEX Fabric Image Database | Primary | [AITEX](https://www.aitex.es/afid/) |
| VisA | Primary (12 categories) | [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff), CC BY-NC-SA 4.0 |
| TSFabrics | Primary (7 clusters) | Kaggle; run in the author's Kaggle account |
| MVTec AD 2, Fabric | Secondary | [MVTec](https://www.mvtec.com/company/research/datasets/mvtec-ad-2), CC BY-NC-SA 4.0 |

The manifests in `study/manifests/` list every file used, with its SHA-256; the runners refuse to run on
a mismatch. TSFabrics input images were not hashed; its run outputs are
(`study/manifests/tsfabrics_v6_outputs.sha256`).

## Checking the numbers without images

The intervals, contrasts and tables can be recomputed from the saved per-image histograms, without any dataset or
GPU.

1. Clone the repository (the main branch includes the TSFabrics fix that release v1.0.1 lacks):
   ```bash
   git clone https://github.com/Tinonturja/raw-fabrid-study.git
   cd raw-fabrid-study
   ```
2. Download the four zip files and `raw-fabrid-study_v1.0.0_SHA256SUMS.txt` from the
   [v1.0.1 release](https://github.com/Tinonturja/raw-fabrid-study/releases/tag/v1.0.1), check them
   (`shasum -a 256 -c` against the first block of the list) and unzip them inside `study/`:
   ```bash
   cd study
   for z in /path/to/raw-fabrid-study_v1.0.0_*.zip; do unzip -n "$z"; done
   ```
3. Install the pinned environment (Python 3.13):
   ```bash
   python3.13 -m venv .venv && .venv/bin/pip install -r ../requirements-audit.txt
   ```
4. Re-run the analyses:
   ```bash
   .venv/bin/python code/test_audit_fixes.py
   for d in rawfabrid aitex visa tsfabrics mvtec_fabric; do .venv/bin/python code/p5_analyze.py --dataset $d; done
   .venv/bin/python code/p5_e1_dino_size.py --analyze
   .venv/bin/python code/p5_e2_bank_layout.py --analyze
   .venv/bin/python code/e2_rankings.py
   ```
   Each command rewrites the corresponding `analysis.json`; `git diff` should show no change beyond the last digits
   on a different platform.

| Zip file | Contents |
|---|---|
| `numerical_p1_p4` | Protocols 1 to 4: per-roll outputs of the RAW-FABRID coverage, control and label-free experiments |
| `numerical_p5_core` | Protocol 5 RAW-FABRID, AITEX (incl. three-seed check), TSFabrics, MVTec AD 2 Fabric; fragmentation; pre-correction analysis files |
| `numerical_p5_visa` | Protocol 5 VisA, all 12 categories |
| `numerical_followups_e1_e2` | Exploratory analyses E1 and E2 |

Memory banks (`*.pt`) are not archived; they are rebuilt by the runners, and their SHA-256 values are recorded in
the per-unit records and the run log.

## Re-running the experiments from images

The reference runs used Python 3.13 with [`requirements-audit.txt`](requirements-audit.txt) (PyTorch 2.15.0,
torchvision 0.29.2) on an Apple-silicon laptop (MPS, 8 GB memory). CUDA and CPU also work; floating-point scores can
differ slightly across hardware. Model weights: torchvision `wide_resnet50_2-95faca4d.pth` and DINOv2
`dinov2_vits14_pretrain.pth` (SHA-256 values in the run log). Run from `study/`, replacing the paths:

```bash
PY=.venv/bin/python
$PY code/tests_p5.py --aitex /path/to/aitex
$PY code/p5_run.py --dataset rawfabrid --data /path/to/RAW_FABRID.zip --families wrn dino
$PY code/p5_run.py --dataset aitex     --data /path/to/aitex          --families wrn dino
$PY code/p5_run.py --dataset visa      --data /path/to/VisA           --families wrn dino
$PY code/p5_run.py --dataset mvtec_fabric --data /path/to/mvtec_ad_2/fabric --families wrn dino
$PY code/p5_e1_dino_size.py --data /path/to/VisA
$PY code/p5_e2_bank_layout.py --rawfabrid /path/to/RAW_FABRID.zip --visa /path/to/VisA
```

`--limit 2` gives a quick smoke test on two defective and two clean images per unit. TSFabrics was run on a Kaggle
T4 GPU by a one-cell notebook that downloaded the code folder (then `audit_experiments/code/`) at commit
`80e05ea7f2d80239fca956540442fc9fba226ad0` and ran `p5_tsfabrics_run.py` then `p5_analyze.py --dataset tsfabrics`.
The repository history was cleaned on 23 November 2026 and that commit ID no longer exists on GitHub. It
corresponds to commit `5262947c40ad62b96ba576c38df02a70e66daea2` of the cleaned history, in which the files the
Kaggle run used (`p5_tsfabrics_run.py`, `p5_analyze.py`, `p5_core.py`, `p5_models.py`, `p5_run.py`) are
byte-identical to the originals (same git blob hashes); only a comment in an unrelated Protocol 1 script differs.
The shell scripts `run_*.sh` record the exact sequences used, with the author's local paths. E2 took about 6 hours
on the reference laptop.

## Provenance

- Each protocol was written and fingerprinted before its outputs existed; fingerprints are stored in this
  repository, not with an external timestamping service.
- The run log records every change after the freeze, including two later analysis corrections (per-unit bootstrap
  seeds, tie-aware AP; and the sliver classification for overlapping windows). Pre-correction analysis files are in
  the data archive, and `study/logs/compare_analysis.txt` lists every field that changed.
- One analysis seed (13017) is used throughout; E2 adds three bank seeds.

## Earlier study

`earlier_study/` holds the RAW-FABRID crop-placement work that preceded the main study: global and spatial
baselines, an unseen-roll holdout with ResNet-18 and Swin-T, AITEX and FabriD external tests and a budgeted
rescanning follow-up, with its own protocols and results in `earlier_study/reports/`. From that folder,
`python3 code/verify_results.py` recomputes its committed metrics with the standard library, and
`code/reproduce.py --download` rebuilds it from the RAW-FABRID publisher ZIP (expected SHA-256
`f6b4f82cce2f0220bbab3968a74b5337ebf2bbfd5e33d0548d34e1ebf80f85b9`; the archive is read from `earlier_study/data/`).

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Numerical results, manifests and figures: CC BY 4.0
([`LICENSE-DATA.md`](LICENSE-DATA.md)). Source datasets keep their own licences.

## Citation

Please cite the software as described in [`CITATION.cff`](CITATION.cff) (DOI 10.5281/zenodo.24459807). The mask examples are adapted from
RAW-FABRID v1 (Pérez-Llorens, Albero-Albero and Silvestre-Blanes, CC BY 4.0).
