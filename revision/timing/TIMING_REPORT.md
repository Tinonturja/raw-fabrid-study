# Compute report: training-only timing runs (1 December 2026, updated 12:55)

No test image, mask or label was read. Each stage ran its full bank construction on one unit and scored three
defect-free training frames of the test size (`--timing`), on the 8 GB M1 Mac (MPS, torch 2.15.0, Python 3.13.2).
Outputs of the first round are in `results/q*/timing/` (Q4 one-fit outputs moved to `results/q4/timing_1fit/`); the
log is `logs/timing.log`. The second round (below: Q4 with three fits, OLP) is in `logs/q4_memcheck.log`,
`logs/q4_memcheck_status.tsv` and `logs/olp_timing.log`. Timing outputs are never analysed: the analyzer
rejects them as non-full-stage (checked: `rev_analyze.py q1 --stage timing` refuses).

## Stage status and code version

| Stage (command) | Started | Completed | Status | rev_run.py executed | Protocol draft hash recorded | DINOv2 source |
|---|---|---|---|---|---|---|
| Q1 RAW-FABRID (`q1 --dataset rawfabrid`) | 02:47 | 03:00:46 | complete (5 fits, 3 frames) | 66a27432 | 56132ba4 (draft v2) | not used |
| Q1 AITEX (`q1 --dataset aitex`) | 03:00 | 03:11:01 | complete (5 fits, 3 strips) | 66a27432 | 56132ba4 | not used |
| Q2 AITEX (`q2`) | 03:11 | 03:14:06 | complete (3 seeds, both families) | 66a27432 | 56132ba4 | hub `main` checkout |
| Q4 AITEX (`q4 --dataset aitex --families wrn dino`) | 03:14 | 03:31:27 | complete (both families, 4 bank geometries) | 66a27432 | 56132ba4 | hub `main` checkout |
| Q4 RAW-FABRID (`q4 --dataset rawfabrid --families wrn dino`) | 03:31:31 | 04:10:59 | complete (both families, 4 bank geometries) | pre-pinning version, most likely 66a27432 (see note) | 4efa24e2 (draft v3) | hub `main` checkout |
| Q3 RAW-FABRID (`q3`) | 04:11:11 | 04:34:44 | complete (3 seeds, greedy and random) | c9367048 (current) | 4efa24e2 | pinned 7764ea0f |

"Complete" means the unit has npz, json and completion record with matching checksum, the log shows "unit done", and
the script printed `TIMING ALL DONE`. The script that ran (`run_timing.sh`) did not record exit statuses, so status
is inferred from the outputs, not from exit codes. `run_timing_v2.sh` records each exit status in
`logs/timing_status.tsv` and stops on the first failure; use it for any further timing.

Code-version notes:
- Q1, Q2 and Q4 AITEX record rev_run 66a27432 and rev_core c2a30224. Their records lack the `dino_repo` key, which
  the pinned code writes, consistent with the code that ran.
- **Q4 RAW-FABRID records the wrong code hash.** Its two records give rev_run fff1c2f1 (WRN-50) and c9367048 (DINOv2),
  but both versions load the pinned DINOv2 source and write `dino_repo`; the run loaded the `main` checkout and wrote
  no `dino_repo`. The old provenance function hashed the files on disk when it was called, after they had been edited
  mid-run. The executed version was therefore an earlier one, most likely 66a27432, but this cannot be proven from the
  records. Fix (in rev_run c9367048 onward): code hashes are taken once at import (`CODE_AT_START`); every record
  stores `code_changed_since_start`; a full-stage save is refused if any code file changed on disk during the run, and
  the analyzer rejects such outputs. Q3 ran under the fixed code and recorded `code_changed_since_start: []`.
- DINOv2 source: the cached `main` checkout and the pinned commit 7764ea0f are byte-identical (`diff -rq`, no
  differences; source-tree SHA-256 041ad5d1... for both, computed 1 Dec 2026). The Q2 and Q4 timings therefore used the
  same DINOv2 code as the pinned runs will.
- Frozen Protocol 5 files (p5_*.py) had their commit-4688a36 hashes in every stage.
- Protocol hashes 56132ba4 and 4efa24e2 are unfrozen drafts. Full runs refuse to start until
  `REVISION_PROTOCOL.sha256` exists and matches.

## Measurements and projections (Mac, full runs, one stage at a time)

Projection = bank builds measured on the timed unit x number of units + median seconds per image x test images
(RAW-FABRID 7 rolls, 255 frames; AITEX 1 unit, 134 strips). Per-image times come from defect-free training frames of
the same size; scoring cost does not depend on labels.

| Stage | Bank build per unit (s) | Median s / image | Projected hours | Peak RSS (GB) | Peak memory footprint (GB) |
|---|---|---|---|---|---|
| Q1 RAW-FABRID, 5 fits | 677 | 10.1 | 2.03 | 1.58 | 6.62 |
| Q1 AITEX, 5 fits | 548 | 5.6 | 0.36 | 1.82 | 6.67 |
| Q2 AITEX, 3 seeds x 2 families | 149 | 8.9 | 0.37 | 0.85 | 3.76 |
| Q4 AITEX WRN-50 (1 fit, 4 geometries) | 430 | 10.3 | 0.50 | 1.10 | 3.52 (stage) |
| Q4 AITEX DINOv2 | 526 | 6.8 | 0.40 | (same process) | (same process) |
| Q4 RAW-FABRID WRN-50 | 958 | 35.1 | 4.35 | 0.81 | 3.77 (stage) |
| Q4 RAW-FABRID DINOv2 | 1,190 | 16.4 | 3.48 | (same process) | (same process) |
| Q3 RAW-FABRID, 3 seeds x 2 selections | 1,364 | 16 (48 s for 3 frames) | 3.79 | 0.62 | 2.06 |
| **Mac total (Q4 with 1 fit)** | | | **about 15.3** | | |

TSFabrics parts A, B and C run on Kaggle and were not timed; part A only hashes files and reads no model.

Caveats:
- The Linux VM was resident and swap was nearly full during timing, so the figures are pessimistic, and the Q4
  RAW-FABRID WRN-50 per-image times varied from 29 to 44 s.
- Peak RSS understates memory use on MPS. The peak memory footprint (from `/usr/bin/time -l`) reached 6.6 GB for Q1
  on an 8 GB machine. Full Q1 runs should be made with the Linux VM and other large applications closed.
- Three frames per stage give a rough per-image estimate only; the projection's uncertainty is perhaps plus or minus
  30 percent (a judgement, not a measured interval).

## Second round: Q4 with three fits (memory check) and OLP (11:05 to 12:51)

Run under rev_run 89e24bef (Q4 set to three fits) and, for OLP, the olp_*.py files as committed before
the run; every record shows `code_changed_since_start: []`. Exit statuses were recorded (`logs/q4_memcheck_status.tsv`:
0 and 0). No swapping occurred in either run. Whether the Linux VM was resident was not recorded; system memory
was 26 to 37 percent free during the runs.

| Stage | Bank builds per unit (s) | Median s / image | Projected hours | Peak RSS (GB) | Peak memory footprint (GB) |
|---|---|---|---|---|---|
| Q4 RAW-FABRID WRN-50, 3 fits x 4 geometries | 2,315 | 64.2 | 9.05 | 1.00 | 4.51 |
| Q4 RAW-FABRID DINOv2, 3 fits x 4 geometries | 3,006 | 19.8 | 7.25 | 0.71 | 2.21 |
| Q4 AITEX, 3 fits (not rerun; three times the one-fit figures, an upper bound) | | | at most 2.70 | | |
| OLP, one leave-one-scan-out fold (Textile_8, held-out scan 1), 1 fit | 210 | 26.7 | 45.4 (77 folds) | 1.60 | **7.61** |

Memory: Q4 with three fits peaks at 4.5 GB and is feasible on the 8 GB Mac. OLP peaks at 7.6 GB, close to the
machine's 8 GB; it ran without swapping, but only with everything else closed, and a memory failure is handled by
section 7 (rerun once, then blocked).

OLP projection. 77 folds x 210 s bank build (4.50 h) + extra source-image loading (each fold's bank windows come from
41 to 459 distinct images, 17,125 loads in total, computed exactly from the fold seeds; measured 0.087 s per load
including the hash check: 0.41 h) + 5,453 pairs x 26.7 s (40.4 h) = **45.4 h with one fit**. With three fits the
bank builds alone add 9 h and scoring is at least as slow, so H_OLP(3) > 48 h. The three timed images took 19.7 to
31.8 s, so the one-fit projection could plausibly fall between about 34 and 54 h. Transfer: the 15-image sample came
at 0.61 MB/s, so the 28 GB front-light subset needs about 13 h (D, reported, not part of the rule).

## Section 6 and 10.7 decisions (applied)

1. H(Q1 RAW-FABRID + AITEX) = 2.03 + 0.36 = 2.39 h ≤ 48: **Q1 keeps 5 fits**.
2. H(Q1 + Q2 AITEX + Q3 + Q4 with 3 fits) = 2.39 + 0.37 + 3.79 + (9.05 + 7.25 + at most 2.70) = at most 25.6 h ≤ 72:
   **Q4 uses 3 fits (23017, 23027, 23037)**, now confirmed with measured three-fit RAW-FABRID timings rather than the
   earlier upper bound (33 h).
3. Not triggered.
4. Section 10.7: H_OLP(3) > 48 h and H_OLP(1) = 45.4 h ≤ 48 h: **OLP runs with 1 fit (23017)**. The margin is small
   (the plausible range above crosses 48 h); the rule is applied to the projection as written, and the outcome is
   recorded before the freeze. If the author prefers a wider margin, the threshold must be changed before freezing,
   not after.

Mac total if everything runs: about 25.6 h (revision) + 45.4 h (OLP) = 71 h of computation, plus about 13 h of OLP
transfer, which can overlap with the revision runs.

## Third round: Kaggle benchmark, Mac reruns and agreement (1 December 2026, 14:05 to 15:30)

All runs used the OLP timing fold only (Textile_8, held-out scan 1, bank from 15 defect-free images of scan 2, three of
those images scored). No test image, mask or annotation geometry was read. Kaggle notebook
`olp-training-only-benchmark` (private), versions 1 (1 fit, 775 s) and 2 (3 fits, 2,172 s), GPU T4 x2 (one GPU used).

| Platform, fits | Per bank (s) | Per pair (s, median of 3) | Peak memory | Software |
|---|---|---|---|---|
| Kaggle T4, 1 fit | 679 | 3.14 (R1 1.47, R2 1.51) | GPU 1.38 GB allocated (1.73 reserved) of 15.6; RSS 4.9 GB of 32 GB | torch 2.11.0+cu130, CUDA 13.0, cuDNN 9.27, Python 3.13.16, driver 580.178.04, 4 vCPU Xeon 2.0 GHz |
| Kaggle T4, 3 fits | 682 (688, 678, 682) | 6.33 | GPU 1.47 GB allocated (1.88 reserved); RSS 5.6 GB | same |
| Mac, 1 fit, 12:46 (after 2 h of Q4) | 210 | 26.7 | footprint 7.6 GB of 8 | torch 2.15.0, MPS |
| Mac, 1 fit, 14:09 (idle machine) | 114 | 10.3 | footprint 5.8 GB | same |
| Mac, 3 fits, 14:37 | 98 (103, 96, 94) | 18.9 | footprint **7.4 GB of 8** | same |

Kaggle banks are slow because the greedy coreset runs on the CPU (as in Protocol 5) on 4 slow vCPUs; Kaggle scoring is
about 3 times faster than the Mac. Every bank hash reproduced exactly on rerun on its own platform (Mac d316b987...,
Kaggle b276b243...). The Mac's speed varies by a factor of about 2.6 with machine state, so the allocation rule uses the
slower Mac figures.

Transfer: OLP server to Kaggle 2.76 MB/s (version 1) and 1.38 MB/s (version 2) with one connection, 24.2 MB/s with 8
parallel range requests; OLP server to Mac 0.61 MB/s. The 15 images fetched on Kaggle were byte-identical to the Mac's.

Agreement (protocol 12.2; `results/olp_agree/agreement_1fit.json`, `seed_spread.json`): identical images, weights, code
and window plans; candidate features relative L2 2.0e-5; coreset Jaccard 0.985; field Spearman 0.993 to 0.996
(PatchCore-style), at least 0.99997 (Gaussian); histogram KS at most 0.0011. Same Mac, two seeds: Jaccard 0.06, field
Spearman 0.27 to 0.48. The three-fit Kaggle outputs (fits 23027 and 23037) were not yet compared with the Mac's because
the Mac disconnected before the download; this comparison is part of the repeat on the frozen code.

OLP projections (all 77 folds; `olp_assign.py` has the exact rule):

| Fits | Kaggle alone | Mac alone (conservative) | Mac alone (idle-machine figures) | Mac plus Kaggle split (rule) |
|---|---|---|---|---|
| 1 | about 20 h | about 45 h | about 18 h | about 14 h Kaggle and 15 h Mac |
| 3 | about 56 h | about 87 h | about 36 h | about 32 h Kaggle and 36 h Mac (feasible) |

GPU quota used today: about 0.8 h of 30 (resets Saturday 5 December, 06:00 GMT+6).

## Fourth round (1 December 2026, evening): three-fit agreement, Mac versus Kaggle

Kaggle version 2 (session 376591715) outputs were compared with the Mac three-fit dump (`results/olp_agree/mac3`) by
`code/olp_agree.py`; output `results/olp_agree/agreement_3fit.json`. Same images, window plan, weights and code on both.

| Fit | Candidate features rel. L2 | Coreset Jaccard | PatchCore-style field Spearman | Gaussian field Spearman | Meets 12.2 |
|---|---|---|---|---|---|
| 23017 | 2.0e-5 | 0.985 | 0.993 to 0.996 | at least 0.99997 | yes |
| 23027 | 1.9e-5 | 0.783 | 0.912 to 0.962 | at least 0.99997 | **no** (Jaccard below 0.9, Spearman below 0.98) |
| 23037 | 1.9e-5 | 0.9998 | 0.9993 to 1.0000 | at least 0.99997 | yes |

Features agree equally well in all three fits; the difference is in the greedy coreset, where a near-tie decided
differently by a 1e-5 feature difference sends the selection down another path (23027 shares only its first 331 of
10,240 selections). Even then the cross-platform field correlation (at least 0.91) stays far above the same-Mac
correlation between two bank seeds (0.27 to 0.48), but the fixed acceptance thresholds of protocol 12.2 are not met
for every fit. Because this divergence is a matter of chance per bank, it would recur in some of the 231 OLP banks.
Decision (authors, 1 December 2026): build every OLP bank on the Mac (protocol 10.7, version 6); see the fifth round.

## Fifth round (2 December 2026, early morning): banks built on the Mac, scored on both platforms

Protocol 10.7 version 6 builds every OLP bank on the Mac. The Mac built the Textile_8 timing fold's three banks three
times (bank hashes identical each time: d316b987..., f80671dd..., 0dde86ca...; 168 to 257 s per bank, slower than the
earlier 94 to 103 s because the runs were started at low priority). Saved bank file: 138 MB per fold. Both platforms then
scored the same 15 training images with that file.

| Measure | Mac vs Kaggle, banks built where scored (three fits) | Mac vs Kaggle, Mac-built banks |
|---|---|---|
| Bank hashes equal | no (all three differ) | yes (all three) |
| Coreset Jaccard, worst fit | 0.783 | 1 (same bank) |
| PatchCore-style field Spearman | 0.91 to 1.00 | 0.99988 to 1.00000 |
| Gaussian field Spearman | at least 0.99997 | at least 0.99997 |
| Histogram KS distance, max | 0.0056 | 0.0003 |

Kaggle (session 376839208, Tesla T4): bank file loaded in about 1 s per fit; 15-image fold scored in 24 s. The Mac
scoring with the saved banks reproduced the Mac's own earlier fields exactly (Spearman 1.0, zero difference).
Outputs: `results/olp_agree/mac_prebuilt`, `results/olp_agree/kaggle_prebuilt`, `results/olp_agree/agreement_prebuilt.json`.
