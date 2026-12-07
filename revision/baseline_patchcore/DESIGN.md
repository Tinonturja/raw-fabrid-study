# Unregistered baseline: anomalib PatchCore on the Protocol 5 test cohorts

Written 5 December 2026, 23:40 +06 (17:40 UTC), BEFORE any baseline image is scored. Author approval: thread message
2026-12-05 17:38 UTC ("go ahead all of it"). This comparison is NOT part of revision protocol v6 (osf.io/3xhvj) and is
reported as an unregistered, post-hoc comparison added in response to the "home-built detectors" objection (R11). It
does not enter the Q1 reading (section 8) or any decision rule. The frozen code in code/ is not changed; this folder
holds its own scripts, which only import the frozen Protocol 5 / revision selection code read-only.

## Implementation
anomalib PatchCore (torch model of the installed anomalib release, version recorded per run), backbone
wide_resnet50_2 (ImageNet weights), layers layer2+layer3, coreset sampling ratio 0.1, num_neighbors 9 - anomalib defaults.
No hyper-parameter is tuned; every setting below is fixed now.

## Arms
- **A_default**: anomalib's default pre-processing for PatchCore exactly as the installed release defines it (resize, and
  centre crop if the release uses one), ImageNet normalisation. The anomaly map is returned at the model input size and
  mapped back to the native 640 x 800 frame by inverting the resize (bilinear); pixels outside a centre crop, if any,
  receive the frame's minimum score (they cannot be flagged). Image score: anomalib pred_score.
- **A_tiled**: the same model with only ImageNet normalisation (no resize, no crop) on native-resolution 256 x 256 tiles
  of the Protocol 5 edge-aligned grid (12 tiles per 640 x 800 frame); tile maps fused by maximum (p5_core.fuse_max).
  Image score: maximum of the fused map.

## Data (TSFabrics, phase 1)
- Test cohorts: exactly the Protocol 5 test selection (kaggle_tsfabrics_rev.p5_subsets; 7 clusters, 2,678 frames),
  identical to Q1 part C.
- Training (memory bank) frames: the Protocol 5 leave-cluster-out reference pool (ref_frames(..., 'cluster'); label-1
  frames of the other clusters of the same texture). Fixed budget for both arms: 300 frames drawn without replacement with
  numpy default_rng(13017) per cluster (all frames if fewer). A_default uses each whole frame; A_tiled uses one grid tile
  per frame, drawn with the same generator (mirrors the Protocol 5 one-random-tile-per-frame bank construction).
- One fit per cluster and arm (seed fixed: torch.manual_seed(13017)); no refits.

## Metrics
Pixel AP pooled within each cluster from native-resolution histograms (p5_core.to_bins / hist / ap_from_hist, the
paper's binning), image AUROC (defect frames positive; normal and cutline frames negative) per cluster; mean over the
7 clusters as in Protocol 5. Reported next to the paper's PatchCore-style R1/R2 values and the Q1 fit means. No
statistical test is attached to the baseline beyond a cluster bootstrap of the A_tiled − A_default difference
(2,000 resamples of clusters, seed 13017), descriptive only.

## Phase 2 (after phase 1): RAW-FABRID and AITEX
Same two arms, same settings, on the Protocol 5 test sets (RAW-FABRID: 7 rolls; AITEX: pooled strips) with the
Protocol 5 bank reference pools and the same 300-source budget, via a private Kaggle dataset uploaded from
Final Package/datasets. The adapters are written before any of those images is scored.
