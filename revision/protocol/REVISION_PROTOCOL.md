# Revision protocol R (draft for freezing), version 6, 1 December 2026

Status: **draft, not frozen**. Freezing = recording its SHA-256 in `REVISION_PROTOCOL.sha256`, after which
`code/rev_run.py` and `code/kaggle_tsfabrics_rev.py` will score test images. Before freezing, the author registers this
text on OSF (author action). The registration covers only this revision. It does not cover, and must not be described
as covering, Protocols 1 to 5 or E1/E2. Only `--timing` runs (training images only) and synthetic tests have been run.
Version 4 applies section 6 to the measured timings (Q4: three fits), adds the OLP extension (section 10, separate from
every decision rule), and fixes the execution order (section 11 and `protocol/EXECUTION.md`). Version 5 replaces the
Mac-only OLP compute rule by a Mac plus Kaggle allocation rule (10.7), adds a canonical OLP image manifest (10.2) and the
cross-platform rules and agreement check (section 12). Version 6 (same day, before freezing) follows the three-fit
agreement check, in which one of three fits failed the 12.2 thresholds through the greedy coreset: every OLP bank is
now built on the Mac and Kaggle scores with those exact bank files (10.7, 12.2); the allocation and its outcome are
recomputed accordingly, and the canonical manifest is in place (10.2).

## 0. Prior knowledge

This protocol was written with all results of Protocols 1 to 5, E1, E2 and the revision audit known, including:
WRN-50 R2 − R1 = −0.028 (RAW-FABRID), −0.027 (VisA), −0.011 (TSFabrics), −0.0003 (AITEX); the AITEX three-seed check;
E2 DINOv2 bank effects of +0.131 (RAW-FABRID) and +0.223 (VisA); and the leave-one-cluster-out sensitivity of the
TSFabrics result. For OLP, only the archive structure, the annotations (counts, areas, scan layout) and timings on
defect-free training images are known; no OLP image has been scored. The questions answer reviewer comments R1, R4,
R5, R6, R8 and R9. They were chosen to measure sources of
variation the paper did not measure, not to change the frozen Protocol 5 decision, which stands as reported.

Existing evidence that is not repeated: E1 (DINOv2 window sizes 256/512/768/full on six VisA categories), E2
(RAW-FABRID and VisA, three bank seeds), the AITEX three-seed check.

## 1. Questions

| ID | Question | Status |
|---|---|---|
| Q1 | How much do five fresh, fully rebuilt banks move the Protocol 5 primary contrast R2 − R1 (WRN-50 PatchCore-style)? | primary for the revision; one reading rule (section 8) |
| Q2 | Does the E2 bank × layout pattern appear on AITEX and TSFabrics? | exploratory, descriptive |
| Q3 | Does replacing E2's random-subsample banks by greedy-coreset banks change the DINOv2 bank effect on RAW-FABRID? | exploratory, descriptive |
| Q4 | How do fixed-bank layout contrasts and matched pipelines change with window size? | exploratory, descriptive |
| OLP | Does the R2 − R1 contrast of the WRN-50 PatchCore-style detector appear on a further dataset with same-fabric, leave-one-scan-out banks? | exploratory, descriptive; separate from every decision rule (section 10) |

## 2. Experiment matrix

### Q1. Bank refits

| Item | RAW-FABRID | AITEX | TSFabrics (Kaggle, part C) |
|---|---|---|---|
| Units | 7 held-out rolls | 1 (pooled strips) | 7 positive clusters |
| Test cohort | Protocol 5: 255 frames (202 defective, 53 clean) | Protocol 5: 103 defective + 31 clean strips | Protocol 5 subsets, 2,678 frames, re-derived and checked against historical IDs (part A) before scoring |
| Eligible reference pool | released `train/good` tiles whose parent is one of the 507 eligible clean frames of another roll (`analysis/rawfabrid_source_frames.json`) | the 960 grid tiles of the 60 clean bank strips | label-1 frames of the other clusters of the same texture (Protocol 5 rule) |
| Reference selection (stream `select`) | 1,000 tiles without replacement | none: all 960 tiles are used, as in Protocol 5 | 1,000 frames, one random grid tile each |
| Positions (stream `sample`) | 128 per tile | 134 per tile | 128 per tile |
| Coreset (stream `coreset`) | greedy, 10,240 of 128,000, 128-d projection | same (128,640 candidates) | same |
| Family / scorers | WRN-50; PatchCore-style (primary), shared Gaussian (secondary, fitted on the same candidates) | same | same |
| Fits | 5 fresh fits, base seeds 23017, 23027, 23037, 23047, 23057 | same | same |
| Layouts | R1 native; R2 edge-aligned 256 grid, max fusion | same (16 windows) | same (12 windows, overlapping) |
| Outputs | 7 units × 255 frames × 20 arms (2 scorers × 2 layouts × 5 fits) | 134 strips × 20 arms | 2,678 frames × 20 arms |

The historical Protocol 5 banks are not part of the five fits. Their sampling differs (RAW-FABRID: the Protocol 1 tile
sample, seed 13017; TSFabrics: seeds 13018/13019) and the banks were not archived (only their SHA-256 values are in
the run records), so the published Protocol 5 values are shown next to the fits as an external reference, not pooled.

Each fit draws all three stages from `numpy.random.SeedSequence(base, spawn_key=(hash(unit),)).spawn(4)`, so a new
base changes reference selection, positions and coreset together, and units are independent streams. Bootstrap
draws use seed 13017 and are shared across fits and layouts.

### Q2. E2 extension

| Item | AITEX (Mac) | TSFabrics (Kaggle, part B) |
|---|---|---|
| Units | 1 | 7 clusters × bank regime |
| Bank regimes | as E2 | (a) leave-cluster-out (Protocol 5); (b) leave-condition-group-out, only for clusters whose group holds other clusters: C1, C4, C5 (G1) and C6, C7 (G4). For C2 (G2) and C9 (G6) the cluster is its whole group, so (b) equals (a) and adds no distinct intervention |
| Source images | all 60 clean bank strips (E2 draws up to 80) | 80 label-1 reference frames drawn with seed 13018 from the regime's pool |
| Candidate windows | 16 grid tiles per strip (960) | 12 grid tiles per frame |
| Banks | E2 code unchanged: 300 windows per seed, equal vectors per window for both banks, paired final pick of 10,240, random subsample | same |
| Full-frame bank | features on the whole 4096 × 256 strip, cells whose centre lies in the window | features on the whole 800 × 640 frame, same rule |
| Seeds | 13017, 13027, 13037 (E2) | same |
| Families | DINOv2 token kNN and WRN-50 PatchCore-style | same |
| Test cohort | all 134 strips | Protocol 5 subsets (2,678 frames) |
| Outputs | 134 × 24 arms | per cluster and regime: frames × 24 arms |

### Q3. Greedy coreset versus random subsample (RAW-FABRID, DINOv2)

Windows: exactly E2's paired candidate windows, reproduced from the manifest alone: for each roll, 80 source frames
drawn with seed 13018 among the frames that supply its 1,000 released reference tiles, and all released reference
tiles of those frames. That gives 208, 198, 178, 207, 188, 222 and 241 windows (Rollo1A to Rollo7A; checked by
`rev_run.py preflight` and a test). E2 itself used all of them (its cap of 300 was never reached). Every window is used;
none is drawn twice.

Candidate pools: 320 vectors per window for each bank kind (≤ 324 valid tokens of a 256-pixel tile; ≥ 324 cells of the
full-frame map lie inside any window), so each pool holds 56,960 to 77,120 vectors, not 128,000. Both selection methods
draw from the same pool: (i) a random subsample of 10,240, with the same rows for both bank kinds; (ii) a greedy coreset
of 10,240 (Protocol 5 formula). The pool is smaller than Protocol 5's, so Q3 tests the selection method on E2's windows;
it does not reproduce the Protocol 5 bank.

Seeds 13017, 13027, 13037: each seed redraws tile positions, full-frame positions, the random pick, and the coreset
projection and start. Windows are fixed (all used). Source frames are loaded through the eligibility file and hash-checked;
each released tile is compared pixel for pixel with its frame. The sampled windows, positions and random pick are saved per
roll (`*__sampling.npz`) with its SHA-256 in the unit record.

Arms: {tile, full-frame bank} × {random, greedy} × {R2, R1} × 3 seeds = 24 per roll; 255 frames × 7 rolls.
WRN-50 is not included: the question concerns the DINOv2 explanation.

### Q4. Window size

| Item | RAW-FABRID | AITEX |
|---|---|---|
| Geometries (h × w) | 128 × 128, 256 × 256, 512 × 512 (512: last column overlaps; 1792 = 3 × 512 + 256) | 256 × 128, 256 × 256, 256 × 512 (native height; never padded to 512 high) |
| Families | WRN-50 PatchCore-style and DINOv2 token kNN | same |
| Source material | all eligible clean frames of the other rolls, whole frame verified normal (no mask, flagged clean, no defect patch); every frame hashed | 60 clean bank strips |
| Bank B_g for geometry g | windows of geometry g on the edge-aligned grid of the source frames, drawn without replacement (stream `select`) | same |
| Bank B_full | features on whole source frames (RAW-FABRID: all eligible frames of the other rolls, about 440; AITEX: 60 strips) | same |
| Candidates | 128,000 per bank; windows n = min(available, max(1,000, ceil(128,000 / valid positions))), k = ceil(128,000 / n) ≤ valid positions (table below) | same |
| Coreset | greedy 10,240 | same |
| Arms per family and fit | R2_g with B_g; R1 with B_g; R2_g with B_256; R1 with B_full | same |
| Fits | 3: bases 23017, 23027, 23037 (section 6 applied; `rev_core.Q4_FITS`) | same |

Candidate plans (verified in `code/rev_tests.py`):

| Window | WRN-50 valid positions | WRN-50 windows × vectors | DINOv2 valid tokens | DINOv2 windows × vectors |
|---|---|---|---|---|
| 128 × 128 | 256 | 1,000 × 128 | 81 | 1,581 × 81 |
| 256 × 256 | 1,024 | 1,000 × 128 | 324 | 1,000 × 128 |
| 512 × 512 | 4,096 | 1,000 × 128 | 1,296 | 1,000 × 128 |
| 256 × 128 (AITEX) | 512 | 1,000 × 128 | 162 | 1,000 × 128 |
| 256 × 256 (AITEX) | 1,024 | 960 × 134 | 324 | 960 × 134 |
| 256 × 512 (AITEX) | 2,048 | 480 × 267 | 648 | 480 × 267 |
| full frame (RAW-FABRID / AITEX) | 28,672 / 16,384 | ~440 × ~291 / 60 × 2,134 | 9,344 / 5,256 | same rule |

The number of windows, and so the area of normal fabric seen, differs between geometries. That is a consequence of a
fixed candidate budget and is reported with every result.

Contrasts (all exploratory):
1. Fixed-bank layout contrast at geometry g: AP(R2_g, B_g) − AP(R1, B_g). The bank is held fixed; only the layout changes.
2. Fixed-bank window-size contrast: AP(R2_g, B_256) − AP(R2_256, B_256).
3. Matched-pipeline contrast: AP(R2_g, B_g) − AP(R1, B_full). Both the layout and the bank construction change; it
   compares two complete pipelines, not layouts.

DINOv2 at different window sizes changes several things at once: inputs are reflect-padded to multiples of 14
(128 → 140, 8.6% padded rows and columns; 256 → 266, 3.8%; 512 → 518, 1.2%; AITEX 256 × 128 → 266 × 140), the
positional embedding is interpolated to a different grid, the context per token changes, and the number of windows per
image changes. Q4 therefore measures pipeline sensitivity to window size; it cannot attribute an effect to context.
A spatially aligned control would need windows whose origins fall on the 14-pixel token lattice of the full frame and
an explicit mapping of physical feature positions; it is not part of this protocol.

## 3. Data identity

- RAW-FABRID, AITEX: frozen Protocol 5 manifests; every test image and mask hash-checked at read. New source frames for
  Q4 and the Q1 tile pool: `analysis/rawfabrid_source_frames.json` (507 frames with SHA-256); every reference tile read
  is hashed into the output record.
- TSFabrics: no historical input hashes exist. Part A re-derives the Protocol 5 subsets with the frozen selection code,
  compares IDs, labels, sizes and defect-pixel counts with `code/tsfabrics_historical_records.json` (extracted from the
  historical output records, SHA-256 e1232830...), and hashes every file used now. Part A reads no model and scores
  nothing, so it is run before the freeze and its outcome is written into this section. Parts B and C refuse to run
  unless part A passed for all seven clusters. If part A fails, the author decides before freezing either to drop
  TSFabrics from Q1/Q2 (reported as not run, with the differences) or to amend this section and the code to run on the
  current files with the differences listed; historical identity is not claimed either way.
- Part A outcome (2 December 2026, Kaggle private notebook `tsfabrics-revision-part-a`, CPU, Internet off; inputs
  `fabric-defect-dataset` version 1 and the private package `raw-fabrid-revision-code`, `PACKAGE.sha256` identical to
  the Mac's): **passed**. All seven clusters reproduce the historical test IDs with no mismatching record (IDs, labels,
  frame sizes, defect-pixel counts): C1 650, C2 110, C4 356, C5 62, C6 650, C7 650, C9 200 frames (2,678 in total).
  80726 files hashed for parts B and C. Report: `results/tsfabrics/A_identity.json` (SHA-256 f0ba37f3...); log:
  `results/tsfabrics/part_a_kaggle/tsfabrics-revision-part-a.log`. Historical input hashes were never recorded, so
  identity rests on these record-level checks.

## 4. Pipelines

Unchanged from Protocol 5 unless stated: feature extractors, reflect padding to multiples of 14 for DINOv2, map
restoration (bilinear to the input size, DINOv2 via the padded size and crop, Gaussian σ = 4), max fusion of window
maps (one score per unique native pixel), histograms with 5,000 bins per unit of log1p(score), tie-aware AP.
Model weights: torchvision `wide_resnet50_2-95faca4d.pth` and `dinov2_vits14_pretrain.pth`, SHA-256 as in the Protocol 5
run log (re-downloaded 1 Dec 2026, hashes identical). DINOv2 source is pinned to commit
7764ea0f912e53c92e82eb78a2a1631e92725fc8, the head of `main` since 3 June 2026 (checked 1 Dec 2026), loaded as
`facebookresearch/dinov2:7764ea0f...`; the SHA-256 of its Python source tree is recorded with every run. Protocol 5
loaded `main` on 21 November 2026, so it should have used this commit unless the branch history was rewritten; the
historical "concatenated hub sources" hash in the run log could not be reproduced because its method was not recorded.

## 5. Uncertainty

- **Q1, RAW-FABRID and TSFabrics (banks fitted per unit).** Fits are nested in units: each unit's five banks are built
  for that unit only. Two-stage bootstrap: resample units with replacement, then fits with replacement within each
  sampled unit; statistic = mean over units of the within-unit fit mean; 2,000 draws, seed 13017. Reported with:
  the unit-only bootstrap of fit-averaged unit effects, the exact sign-flip test on those (two-sided, exhaustive;
  minimum attainable p = 2/2^7 = 0.016 for 7 units), per-unit fit SD, between-unit SD of fit means, per-fit means,
  leave-one-unit-out means. Seven units remain seven units; five fits do not multiply them.
- **Q1, AITEX (one bank for the pooled cohort).** Estimand: the R2 − R1 contrast averaged over bank fits, each fit's bank
  applied to every strip. Each bootstrap draw resamples strips (shared by all fits and both layouts) and resamples the five
  fits with replacement; the statistic is the mean over the drawn fits of the pooled-AP contrast recomputed from that fit's
  weighted summed histograms. No draw mixes fits across strips; per-strip AP is never averaged. Also reported: each fit's
  own strip-bootstrap interval, and, as a secondary estimand, the contrast for a single randomly fitted bank (one fit drawn
  per bootstrap draw).
- **Q2, Q3, Q4.** RAW-FABRID and TSFabrics: two-stage bootstrap (units, then seeds or fits within units) and the sign-flip
  test on seed-averaged unit effects. AITEX (Q2 seeds, Q4 fits): the fit-averaged procedure above, with seeds in place of
  fits where applicable (Q4 AITEX: three fits, strips and fits resampled). Seed- and fit-level estimates always shown.
- **TSFabrics bank regimes (Q2).** Compared only on the five clusters where the regimes differ (C1, C4, C5, C6, C7), as
  paired within-cluster, within-seed differences (group-held-out minus cluster-held-out), so the cohort is identical and
  only the bank changes. C2 and C9 enter the leave-cluster-out summary only.
- **VisA.** Not rerun. Any VisA category-level resampling shown in the revision is labelled as a sensitivity analysis
  distinct from the paper's within-category image bootstrap.
- Intervals are unadjusted percentile 95% intervals. Q2 to Q4 are descriptive and support no claim by p-value.

## 6. Compute budget and deterministic fallback

Measured by `code/run_timing.sh` (training images only) before freezing; see `timing/TIMING_REPORT.md`.
Let H(x) be the projected Mac wall-clock hours of experiment set x from those measurements, with the Linux VM and other
large applications closed. Rules, applied in order and recorded in the frozen copy before any test score:
1. Q1 always uses 5 fits on RAW-FABRID and AITEX. If H(Q1 RAW-FABRID + AITEX) > 48, Q1 uses 3 fits (23017, 23027, 23037).
2. Q4 uses 3 fits if H(Q1 + Q2 AITEX + Q3 + Q4 with 3 fits) ≤ 72; otherwise 1 fit (23017).
3. If H with 1 Q4 fit still exceeds 72, Q4 DINOv2 on RAW-FABRID is dropped first, then Q3 seeds are reduced to 13017.
TSFabrics parts run on Kaggle and are bounded by Kaggle's session limit; a cluster that cannot finish is recorded as blocked.

Applied on 1 December 2026 (`timing/TIMING_REPORT.md`): H(Q1 RAW-FABRID + AITEX) = 2.4 h, so Q1 uses 5 fits;
H(Q1 + Q2 AITEX + Q3 + Q4 with 3 fits) is at most 25.6 h (Q4 RAW-FABRID measured with three fits: WRN-50 9.05 h,
DINOv2 7.25 h; Q4 AITEX bounded at 2.7 h), so Q4 uses 3 fits; rule 3 is not triggered. Peak memory footprint with three
Q4 fits: 4.5 GB.

## 7. Failure, resume and stopping rules

- Stop on any hash mismatch, missing unit, missing arm, image-ID mismatch, mask/image size mismatch or non-finite field.
- Preflight (`rev_run.py preflight`, manifest only) must pass for every unit before any run: Q1 pools, Q3 windows and
  pools, Q4 candidate plans.
- Resume only at unit boundaries and only into the same experiment: a completed unit is accepted only if its npz matches its
  completion record and its metadata matches the current run (question, dataset, unit, family, seeds, exact arm set,
  protocol, code, weights and DINOv2 revision) and every arm holds one histogram per recorded image. A mismatching completed
  unit stops the run and is never deleted automatically; incomplete units are discarded and rerun from the same seeds.
- Kaggle parts B and C refuse to run unless the frozen protocol and its digest are present and part A passed (identical IDs
  and records for all seven clusters); every TSFabrics file read in B and C is checked against part A's hash manifest.
- Code hashes are taken when a process starts. A full or smoke output is not saved if any revision or OLP code file
  changed on disk during the run; timing outputs record the changed files instead. No code file is edited while a
  scoring run is in progress.
- The analysis (`rev_analyze.py`, `olp_analyze.py`, with `rev_validate.py`) validates every expected unit before any
  comparison: completion record, SHA-256 of the histograms against that record and the metadata, full stage only
  (smoke and timing outputs are never analysed), labels against the file name, the exact expected arm set, required
  provenance, the frozen protocol hash, the commit-4688a36 hashes of the Protocol 5 files, the pinned DINOv2 source,
  no code change during the run, one code/model/protocol identity across files, array integrity, and exactly the
  expected image IDs with their defect flags (and defect-pixel counts where a reference exists). Unexpected files in
  an output folder are reported. If anything fails, no comparison is computed and the problems are written to
  `inventory_check.json`; `--allow-incomplete` only changes the exit status.
- The timing script records each stage's exit status and fails if any stage fails.
- A unit that fails for memory is rerun once alone; a second failure is recorded as blocked, not substituted.
- Smoke tests (`--limit 2`) score test images, so they run only after the freeze; they write to `smoke/` and are never
  analysed. Timing runs read no test image.

## 8. Reading of Q1 (fixed before scoring)

For each of RAW-FABRID, AITEX and TSFabrics, report: the fit-averaged R2 − R1 with the two-stage (or whole-study)
interval; whether it is ≤ −0.01 with the interval below zero; the ratio of within-unit fit SD to between-unit SD; and
the range of the five fit-level means. If, on a dataset that met the Protocol 5 criterion, the fit-averaged estimate
lies above −0.01 or its two-stage interval includes zero, the revision states that the Protocol 5 result for that
dataset is not stable to bank refitting. The Protocol 5 decision itself is not re-decided. No other result, including Q2 to Q4
and the OLP extension, enters this reading.

## 9. Artefacts

Per unit: npz histograms; json with question, dataset, unit, stage, bank records (base seed, stream states, windows,
sources with hashes, candidates, bank SHA-256, build time), per-image records (id, defect, defect pixels, size, timing),
peak resident memory of the process (OS-reported, not accelerator memory), provenance (code SHA-256 of every revision
and frozen file used, weights SHA-256, Python/PyTorch/NumPy versions, device, platform, protocol SHA-256), and a
completion record. Chronology ledger: protocol SHA-256, OSF registration time (author), first-score time from logs.

## 10. OLP extension (separate from every decision rule)

10.1 Status and separation. OLP (Rippel, Zwinge and Merhof, Sensors 2022; CC BY-NC-SA 4.0) is an additional,
exploratory dataset for reviewer comment R1. Its results are reported in their own section, are not pooled with any
other dataset, do not enter the reading of Q1 (section 8), and do not re-open the Protocol 5 decision or its
criterion. It is run only if the compute rule (10.7) allows; otherwise it is reported as not run, with the reason.

10.2 Data identity. No published file hashes exist. Annotations: the 38 `Textile_<id>/dataset.json` files read from the
archive on 1 December 2026 (`audit/olp/files/`, member list `audit/olp/members.tsv`, SHA-256 ee3714d2...). Images are
fetched by HTTP range from `www.lfb.rwth-aachen.de/download/olp-dataset.tar` with `code/olp_fetch.py`, which checks each
file's length against its tar header and writes `FILES.sha256`; every image read is checked against that manifest and
its hash is stored in the unit record. Only front-light images (`*_fl*.png`, RGB, 2448 × 2050) are fetched or read.
Before the freeze, one CPU-only Kaggle session (`kaggle_olp_manifest.py`, no model) fetches all 5,453 front-light
images of the eligible fabrics and writes the canonical manifest `code/olp_frontlight_manifest.sha256`, frozen with the
code. Smoke and full runs on either platform check every image against it and record its hash (`--manifest`).
Done 1 December 2026 (Kaggle CPU session 376779716, 244 s, about 120 MB/s with 8 connections): 5,453 images, counts per
fabric equal to the audit, no repeated hash; `code/olp_frontlight_manifest.sha256`, SHA-256 5136ee1f.... The 15 images
fetched earlier on the Mac all match it.

10.3 Units and eligibility. A fabric is a category and a subfolder is a scan (a sequence or grid of contiguous views);
neither is shown to be an independent acquisition. Eligible fabrics have at least two scans and at least two scans
containing a faulty pair: Textile 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 16, 18, 21, 23, 24, 28, 29, 31, 38
(21 fabrics, 77 scans, 5,453 pairs, 455 faulty; fixed in `olp_core.ELIGIBLE` and checked by `olp_tests.py`). The 17
single-scan fabrics are not used: a bank from the same scan would contain contiguous neighbours of the test images.

10.4 Design. Leave-one-scan-out within fabric. For held-out scan s of fabric f, the bank is built from the defect-free
front-light images of the other scans of f (never from other fabrics, never from scan s); every pair of scan s is
scored with it. Bank: 1,000 windows of 256 × 256 drawn without replacement from the edge-aligned grid (90 windows per
image) of those images (stream `select`), 128 WRN-50 positions per window (stream `sample`), greedy coreset of 10,240 of
128,000 (stream `coreset`), shared Gaussian fitted on the same candidates; streams from
`SeedSequence(base, spawn_key=(hash("olp|f|s"),))`. Layouts: R1 native full frame; R2 edge-aligned 256 × 256 grid with
max fusion (as Protocol 5). Scorers: WRN-50 PatchCore-style (primary), shared Gaussian (secondary). Fits: 10.7. Masks:
union of the instance segmentations of each image (COCO RLE), checked against the stored areas and against the
clean/faulty file prefix. DINOv2 is not run on OLP: the R1 layout and the full-frame bank need native inference on
2448 × 2050 frames (about 25,700 tokens), beyond the available memory; this is stated as a limitation.

10.5 Estimand. Three eligible scans contain no defect (Textile_6 scans 3, 4, 6), so per-scan AP is undefined for them.
Primary estimand: for each fabric, pixel AP pooled over all its scans (each scan scored by its own leave-one-scan-out
bank; scan histograms summed; tie-aware AP as section 4), contrast AP(R2) − AP(R1) with the same banks, averaged over
fits; summary = unweighted mean over the 21 fabrics. Defect-free scans contribute negatives only.

10.6 Uncertainty and reading. Two-stage bootstrap (2,000 draws, seed 13017): fabrics with replacement; within each
sampled fabric, scans with replacement stratified into scans with and without defects (each stratum keeps its size);
then fits with replacement. Also reported: number of fabrics with a negative contrast, the exact sign-flip p across
fabric contrasts (descriptive), leave-one-fabric-out means, per-scan contrasts for scans with defects (descriptive).
All OLP results are descriptive and conditional on these 21 fabric categories; no claim about independent units or
generalisation across acquisitions is made from them, and no threshold is applied.

10.7 Hardware allocation, bank platform and fit count (revised 1 December 2026, applied before freezing).
Banks. Every OLP bank (all folds, all fits) is built on the Mac (`olp_core.BANK_PLATFORM`). The greedy coreset is
sensitive to near-ties: in the three-fit agreement check (12.2) a 1e-5 feature difference sent one of three fits down a
different selection path. Building every bank on one platform removes that source of platform dependence. Banks for
fabrics scored on Kaggle are built with `olp_run.py --build-banks` (`code/run_olp_banks_for_kaggle.sh`), saved one file
per fold with their SHA-256 in `BANKS.sha256`, copied to Kaggle through Google Drive, and loaded with `--banks`, which
checks the file hash, fold, seeds, source images, tensor digests and the builder's code and WRN-50 weight hashes.
`olp_analyze.py` refuses any unit whose banks were not built on the Mac.
Scoring. Each eligible fabric is scored entirely on one platform, the Mac (MPS) or Kaggle (one Tesla T4), never split
within a fabric. Projected hours follow from the training-only timings in `timing/TIMING_REPORT.md`, fixed in
`code/olp_assign.py`: Kaggle T4 3.14 s (1 fit) or 6.33 s (3 fits) per scored pair, fetching at 24 MB/s (measured on the
benchmark; the manifest session later reached about 120 MB/s, so this is conservative) and 30 s per fold for the bank
file transfer (assumed); Mac with the slower of its two measurements, 210 s per bank and 26.7 s per pair for 1 fit, and
180 s per bank and 49.0 s per pair for 3 fits. A fabric scored on Kaggle costs Kaggle its scoring and the Mac its bank
builds; a fabric scored on the Mac costs the Mac both. Capacities: Kaggle 45 GPU hours (two weekly quotas of 30 h, minus
15 h reserved for TSFabrics parts B and C and reruns); Mac 48 h after the revision stages; no fabric longer than 11 h on
Kaggle (12 h session limit). `olp_core.allocate` assigns fabrics longest first to the choice whose largest
load-to-capacity ratio is lowest. Rule: OLP uses 3 fits (23017, 23027, 23037) if this assignment is feasible with 3
fits; otherwise 1 fit (23017) if feasible with 1 fit; otherwise OLP is not run. The assignment and fit count are
written to `code/olp_assignment.json` by `code/olp_assign.py` and frozen with the code; `olp_analyze.py` refuses any
unit scored on a platform other than its fabric's assigned one.
Applied on 1 December 2026 (`code/olp_assignment.json`, SHA-256 9e7676f4...): with 3 fits all 21 fabrics are scored on
Kaggle (5,453 pairs, about 10.6 GPU hours, largest fabric Textile_6 about 1.2 h) and the Mac builds all 231 banks
(77 folds × 3 fits, about 12.7 h conservative). **OLP uses 3 fits** (`olp_core.OLP_FITS`). Kaggle scoring of a fabric
starts once its banks are on Drive. The earlier allocations (version 4: Mac only, 1 fit; version 5: split with banks
built where scored) are withdrawn.

## 11. Order of execution

The exact commands are in `protocol/EXECUTION.md`. Order: (1) Kaggle part A (identity only, no scoring) and its
result recorded in this protocol; (2) OLP canonical manifest (Kaggle CPU session, no model) and `olp_assign.py` on the
Mac, outcomes written into 10.7; (3) agreement check repeated on the final code (12.2); (4) OSF registration of this
text (author); (5) freeze: SHA-256 of this file in `REVISION_PROTOCOL.sha256`; (6) tests and preflight; (7) smoke tests
on one unit per stage (never analysed); (8) Mac: OLP banks for all fabrics first (`run_olp_banks_for_kaggle.sh`), each
fabric's bank files copied to Drive as soon as they are complete, then stages Q1 to Q4; concurrently Kaggle scores each
OLP fabric once its banks are available, then TSFabrics parts B and C; (9) analysis on the Mac. No code file is changed
between the freeze and the last scoring run; a needed change is a dated amendment and invalidates outputs made before it.

## 12. Two platforms: identity and agreement

12.1 Fixed across platforms: code files (SHA-256), frozen Protocol 5 files, WRN-50 weights (SHA-256 95faca4d...),
seeds and stream keys, window and position plans (NumPy, platform-independent), image bytes (canonical manifest),
preprocessing, histogram binning and output validation. Recorded per unit: device, accelerator name, torch, CUDA and
cuDNN versions, platform. Mac: torch 2.15.0 (MPS). Kaggle: torch 2.11.0+cu130, CUDA 13.0, cuDNN 9.27, Tesla T4.

12.2 Agreement check on training inputs (run 1 December 2026 with the timing fold; repeated on the frozen code before
any scoring): same fold, seed 23017, same 15 defect-free images on both platforms. Acceptance: identical image hashes,
weights, code and window plans; candidate features relative L2 difference ≤ 1e-3; coreset overlap (Jaccard) ≥ 0.9;
Spearman correlation of score fields ≥ 0.98 for every scorer, layout and image; and every cross-platform field
correlation larger than the same-Mac correlation between two bank seeds (23017 versus 23027). Measured: candidate
features relative L2 2.0e-5 (99.5% bit-identical in half precision); Gaussian mean relative difference 1.0e-7; coreset
Jaccard 0.985 (identical for the first 207 of 10,240 selections); field Spearman 0.993 to 0.996 (PatchCore-style) and
at least 0.99997 (Gaussian); histograms Kolmogorov-Smirnov distance at most 0.0011. Same Mac, two seeds: coreset
Jaccard 0.06 and PatchCore-style field Spearman 0.27 to 0.48. Platform differences are therefore far smaller than
refitting differences, and each platform reproduced its own bank hash exactly on rerun. The same check with three fits
(Kaggle session 376591715) failed for one fit: seed 23027 had coreset Jaccard 0.783 and PatchCore-style field Spearman
0.91 to 0.96, below the thresholds above, while seeds 23017 and 23037 passed (`results/olp_agree/agreement_3fit.json`).
The features agreed in all three fits (relative L2 1.9e-5 to 2.0e-5); the greedy coreset diverged at a near-tie. This
led to version 6: every bank is built on the Mac (10.7).
Check with Mac-built banks (2 December 2026; Kaggle session 376839208, Tesla T4): the Mac built the timing fold's three
banks (`olp_run.py --timing --build-banks`; bank hashes d316b987..., f80671dd..., 0dde86ca..., identical on three
separate builds), and both platforms scored the same 15 training images with that file (`--banks`). Measured
(`results/olp_agree/agreement_prebuilt.json`): identical image hashes, weights, code, window plans and bank hashes; score
field Spearman at least 0.99988 for every scorer, layout, image and fit (PatchCore-style 0.99988 to 1.00000, Gaussian
at least 0.99997); 99th percentile relative field difference at most 6.2e-4; histogram Kolmogorov-Smirnov distance at
most 3.0e-4. Every condition above is met for all three fits. Acceptance for this design: identical bank hashes on
both platforms and field Spearman at least 0.98. The check is repeated on the frozen code before any scoring
(`protocol/EXECUTION.md`, step 1d); if it then fails, OLP is not run on Kaggle and the fit count from 10.7 is
recomputed for the Mac alone.

12.3 Revision questions Q1 to Q4 stay on the Mac (as timed); TSFabrics parts B and C stay on Kaggle. No question mixes
platforms within one unit, and no result is pooled across platforms except OLP fabrics, whose platform is fixed by 10.7.
