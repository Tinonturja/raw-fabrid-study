# Why the layout effect is clear on RAW-FABRID and weak on AITEX and TSFabrics: exploratory evidence

**Status: EXPLORATORY, POST HOC, NOT REGISTERED.** Written 6 Dec 2026, after all Q1 to Q4 results were known. Nothing here
changes a registered result or a decision rule. It uses saved outputs and local masks only; no model was run.
Script: `scope_explain.py`. Numbers: `scope_explain.json`. Baseline diagnostics: `baseline_patchcore/diag_aitex_gap.json`.

## 1. Supported by the data: the R2 penalty is a tile-border effect
Each image's R2 − R1 AP (WRN-50 PatchCore-style, mean of the 5 Q1 fits) was compared with the share of its defect pixels
lying within 16 px (one layer3 feature cell) of an internal 256-px tile edge.
- **RAW-FABRID** (202 defective frames): Spearman ρ = −0.55 (p ≈ 2e-17). After controlling for defect area, the partial
  rank correlation is −0.53. When a tile edge cuts a defect region, the mean R2 − R1 is −0.065; when it doesn't, it is
  −0.009. The gap holds within every area tercile where both groups exist: −0.159 vs −0.006, and −0.061 vs −0.014.
- **AITEX** (103 defective strips): ρ = −0.39, partial −0.32. Cut regions average −0.045, uncut −0.004.
- **Exposure differs.** A tile edge cuts a defect in 61% of RAW-FABRID frames but in only 20% of AITEX strips. AITEX
  defects are tiny (median 95 px, against 3,185 px on RAW-FABRID), and most of them sit inside a single tile.

**Reading.** Tiling costs AP where defects straddle tile edges. RAW-FABRID frames (1024 × 1792, 28 tiles) carry larger and
more elongated defects that tiles cut more often, so the penalty is consistent there. On AITEX it applies to few strips,
and the pooled AP is dominated by one strip (below), so the dataset-level contrast is small.

## 2. Supported by the data: AITEX pooled AP is dominated by one strip
Strip 0080_036_01 holds 48% of all AITEX defect pixels, and it takes 46–82% of every scorer's top 0.1% of pixels. Any
pooled AITEX AP, and any pooled R2 − R1 on AITEX, mainly reflects how that single defect is ranked. Per-strip AP is
reported alongside for that reason.

## 3. TSFabrics, tested on Kaggle 6 Dec (masks and images only; tsf_scope_kaggle.py, scope_metrics.py, scope_test.py -> scope_test.json)
Every dataset uses the same metric: the share of defect pixels that no tile sees from at least 16 px inside its internal edges
(with max fusion, a pixel near one tile's edge but deep inside an overlapping tile is "covered").
- **Overlap reduces exposure (supported).** TSFabrics' 640 × 800 frames need overlapping tiles. Without the overlap, 28.6% of
  the frame would lie in an edge band; with it, only 12.6% is exposed. RAW-FABRID and AITEX grids don't overlap (19.1% and
  11.7%). Mean exposed share of defect pixels: TSFabrics 0.088, AITEX 0.145, RAW-FABRID 0.208. A tile edge cuts a defect
  region in 31% of TSFabrics defect frames, against 20% on AITEX and 61% on RAW-FABRID.
- **The same mechanism operates inside TSFabrics (supported).** Per image (1,164 defect frames), R2 − R1 vs exposed share
  gives ρ = −0.56, or −0.46 after controlling for area. Cut frames average −0.057; uncut frames average −0.0015. The penalty
  is just as real, but fewer defects are exposed, so the mean per-image R2 − R1 is −0.019, against −0.043 on RAW-FABRID.
- **C2/C9: "large defects" is NOT supported; very low contrast is.** Large defects (≥ 6,000 px) outside C2 and C9 are detected
  well (mean per-image R1 AP 0.83, n = 239, mostly C4), but inside C2 and C9 they are not (0.43, n = 62). What sets C2 and C9
  apart is contrast. Their defects barely differ from the surrounding fabric: median grey-level contrast is 0.41 and 0.16
  ring-SDs, the lowest of all clusters, against 1.63 for C4 and 0.71 to 2.20 for the rest. Across all TSFabrics defect
  images, per-image R1 AP rises with contrast (ρ = 0.55). Area and contrast are correlated (ρ = −0.63), so contrast is the
  better descriptor, not a proven cause. The failure occurs without tiling as well (per-image R1 AP 0.18 and 0.40), so it
  is a detector limit on faint defects, not a layout effect.

## 4. What not to claim
- Not that the effect "does not apply" to AITEX or TSFabrics. The border mechanism is present on AITEX too (ρ = −0.39).
  It affects fewer images there.
- Not that any dataset property causes the difference. These are correlations found after the results were seen.

## Suggested wording for a scope-and-limits paragraph
"The R2 − R1 penalty concentrates in defects that cross tile edges. Per image, it tracks the share of defect pixels near
an internal tile edge on all three datasets (RAW-FABRID ρ = −0.55, TSFabrics ρ = −0.56, AITEX ρ = −0.39; exploratory, post
hoc). Overlapping tiles on TSFabrics' smaller frames reduce that exposure. RAW-FABRID's whole-roll frames
expose many defects to tile edges (61% of defective frames), whereas AITEX's small defects rarely cross one (20%), and
pooled AITEX AP is dominated by a single strip holding 48% of all defect pixels. The effect should therefore be expected
where defects are large relative to the tile and frames are tiled without overlap. We recommend that practitioners
measure it on their own line rather than assume it."
