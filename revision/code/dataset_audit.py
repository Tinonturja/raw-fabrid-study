"""Label-only dataset characterization from the actual files (no detector).

For each dataset: image sizes, mask decoding as in Protocol 5 (Amendment 1, A1), 8-connected components,
component areas, bounding boxes, elongation (long/short bbox side), size relative to 256-pixel windows,
foreground prevalence. Release vs evaluated cohort are reported separately where both are available.
TSFabrics images are not on this machine: its numbers come from (a) the pilot's full-release mask audit
(mask_audit.csv, computed on Kaggle 2026-09-24) and (b) the Protocol 5 per-image records (defect_px).
Run: python3 code/dataset_audit.py  (writes analysis/dataset_audit.json)
"""
import json, io, zipfile, csv, pathlib, collections, sys, time
import numpy as np, cv2
from PIL import Image

FP = pathlib.Path(__file__).resolve().parents[2] / "Final Package"
DS = FP / "datasets"; MAN = FP / "repository/study/manifests"
OUT = pathlib.Path(__file__).resolve().parents[1] / "analysis"
WIN = 256

def comps(mask):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    rows = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        rows.append({"area": int(a), "bw": int(w), "bh": int(h)})
    return rows

def summarize(comp_rows, fg_per_img, n_pix_per_img, sizes, extra=None):
    a = np.array([r["area"] for r in comp_rows]); w = np.array([r["bw"] for r in comp_rows]); h = np.array([r["bh"] for r in comp_rows])
    el = np.maximum(w, h) / np.maximum(1, np.minimum(w, h))
    q = lambda v: {k: float(np.percentile(v, p)) for k, p in [("min", 0), ("p10", 10), ("median", 50), ("p90", 90), ("max", 100)]} if len(v) else None
    fg = np.array(fg_per_img, float); npx = np.array(n_pix_per_img, float)
    s = {"n_images_with_mask": len(fg_per_img), "n_components": int(len(a)),
         "components_per_image": q(np.array([0])) if False else None,
         "area_px": q(a), "bbox_w": q(w), "bbox_h": q(h), "elongation_bbox": q(el),
         "share_components_longer_than_256": float(np.mean(np.maximum(w, h) > WIN)) if len(a) else None,
         "share_components_area_below_1pct_window": float(np.mean(a < 0.01 * WIN * WIN)) if len(a) else None,
         "foreground_share_per_defective_image": q(fg / npx) if len(fg) else None,
         "pooled_foreground_share_defective_images": float(fg.sum() / npx.sum()) if len(fg) else None,
         "total_defect_pixels": int(fg.sum()),
         "image_sizes_WxH": {f"{k[0]}x{k[1]}": v for k, v in collections.Counter(sizes).most_common()}}
    if extra: s.update(extra)
    return s

res = {}
t0 = time.time()

# ---------------- RAW-FABRID ----------------
z = zipfile.ZipFile(DS / "RAW_FABRID.zip")
meta = list(csv.DictReader(io.StringIO(z.read("RAW_FABRID/RAW_FABRID_HighRes_Metadata.csv").decode())))
masks = sorted(n for n in z.namelist() if n.startswith("RAW_FABRID/masks/") and n.endswith(".png"))
imgs = set(n.split("/")[-1] for n in z.namelist() if n.startswith("RAW_FABRID/images/") and n.endswith(".png"))
man = json.load(open(MAN / "rawfabrid_manifest.json"))
cohort = {n: (roll, v["defect"]) for roll, r in man["rolls"].items() for n, v in r["frames"].items()}
meta_by = {m["filename"]: m for m in meta}
rel_rows, rel_fg, rel_np, sizes = [], [], [], []
coh_rows, coh_fg, coh_np = [], [], []
per_roll = collections.defaultdict(lambda: {"defective_eval": 0, "clean_eval": 0, "defect_px": 0, "components": 0})
area_check = []
grey_masks = 0
for n in masks:
    fn = n.split("/")[-1]
    m = np.array(Image.open(io.BytesIO(z.read(n))).convert("L"))
    if len(set(np.unique(m)) - {0, 255}): grey_masks += 1
    b = m >= 128; c = comps(b); sizes.append((m.shape[1], m.shape[0]))
    rel_rows += c; rel_fg.append(int(b.sum())); rel_np.append(b.size)
    if fn in meta_by:
        try: area_check.append((float(meta_by[fn]["total_area_px"]), int(b.sum()), int((m > 0).sum())))
        except ValueError: pass
    if fn in cohort:
        coh_rows += c; coh_fg.append(int(b.sum())); coh_np.append(b.size)
        pr = per_roll[cohort[fn][0]]; pr["defect_px"] += int(b.sum()); pr["components"] += len(c)
for n, (roll, d) in cohort.items():
    per_roll[roll]["defective_eval" if d else "clean_eval"] += 1
ac = np.array(area_check)
rel_meta = collections.Counter((m["roll_id"], m["has_defect"]) for m in meta)
res["rawfabrid"] = {
  "release": summarize(rel_rows, rel_fg, rel_np, sizes, {
      "images_in_release": len(imgs), "masks_in_release": len(masks),
      "masks_without_image": sorted(set(n.split('/')[-1] for n in masks) - imgs),
      "masks_with_values_other_than_0_255": grey_masks,
      "metadata_rows_per_roll": {f"{r}|defect={d}": c for (r, d), c in sorted(rel_meta.items())},
      "defect_types": "not labelled: one COCO category 'fabric_defect'; descriptor gives no classes"}),
  "evaluated_cohort": summarize(coh_rows, coh_fg, coh_np, [(1792, 1024)] * len(coh_fg), {
      "frames": len(cohort), "defective": sum(d for _, d in cohort.values()), "clean": sum(not d for _, d in cohort.values()),
      "per_roll": per_roll}),
  "metadata_area_vs_decoded_mask": {"n": int(len(ac)),
      "max_abs_diff_vs_ge128": float(np.max(np.abs(ac[:, 0] - ac[:, 1]))) if len(ac) else None,
      "n_exact_ge128": int(np.sum(ac[:, 0] == ac[:, 1])), "n_exact_gt0": int(np.sum(ac[:, 0] == ac[:, 2])),
      "median_rel_diff_ge128": float(np.median(np.abs(ac[:, 0] - ac[:, 1]) / np.maximum(1, ac[:, 1])))},
}
print("rawfabrid done", round(time.time() - t0), file=sys.stderr)

# ---------------- AITEX ----------------
am = json.load(open(MAN / "aitex_manifest.json"))
A = DS / "AITEX"
def aitex_mask(stem):
    ms = sorted((A / "Mask_images").glob(stem + "_mask*.png"))
    if not ms: return None
    b = None
    for p in ms:
        x = np.array(Image.open(p).convert("L")) >= 128
        b = x if b is None else (b | x)
    return b
rel_rows, rel_fg, rel_np, sizes = [], [], [], []
coh_rows, coh_fg, coh_np = [], [], []
codes_rel, codes_coh, fab_coh = collections.Counter(), collections.Counter(), collections.Counter()
all_sizes = collections.Counter()
for p in sorted((A / "Defect_images").rglob("*.png")) + sorted((A / "NODefect_images").rglob("*.png")):
    all_sizes[Image.open(p).size] += 1
defect_imgs = sorted((A / "Defect_images").glob("*.png"))
cohort_def = {k for k, v in am["images"].items() if v["role"] == "evaluation_defective"}
for p in defect_imgs:
    stem = p.stem; code = stem.split("_")[1]; codes_rel[code] += 1
    b = aitex_mask(stem)
    if b is None: continue
    c = comps(b); rel_rows += c; rel_fg.append(int(b.sum())); rel_np.append(b.size); sizes.append((b.shape[1], b.shape[0]))
    if p.name in cohort_def:
        coh_rows += c; coh_fg.append(int(b.sum())); coh_np.append(b.size); codes_coh[code] += 1; fab_coh[stem.split("_")[2]] += 1
res["aitex"] = {
  "release": summarize(rel_rows, rel_fg, rel_np, sizes, {"defective_images": len(defect_imgs),
      "all_image_sizes": {f"{k[0]}x{k[1]}": v for k, v in all_sizes.items()},
      "defect_code_counts": dict(sorted(codes_rel.items()))}),
  "evaluated_cohort": summarize(coh_rows, coh_fg, coh_np, [(4096, 256)] * len(coh_fg), {
      "counts": am["counts"], "exclusions": am["exclusions"], "fabrics_in_cohort": dict(sorted(fab_coh.items())),
      "defect_code_counts": dict(sorted(codes_coh.items()))}),
  "acquisition": "linear GigE camera, 4096 px line, 4 px/mm, LED linear lighting, seven mainly plain fabric structures (Silvestre-Blanes et al. 2019); camera model not stated",
}
print("aitex done", round(time.time() - t0), file=sys.stderr)

# ---------------- VisA ----------------
vm = json.load(open(MAN / "visa_manifest.json"))
V = DS / "VisA"
per_cat = {}
all_rows, all_fg, all_np, all_sizes = [], [], [], []
anno = {}
for f in V.glob("*/image_anno.csv"):
    for r in csv.DictReader(open(f)): anno[r["image"]] = r
for img, v in vm["images"].items():
    if v["split"] != "test": continue
    cat = v["category"]; pc = per_cat.setdefault(cat, {"rows": [], "fg": [], "np": [], "sizes": collections.Counter(), "labels": collections.Counter(), "n_test": 0})
    pc["n_test"] += 1
    sz = Image.open(V / img).size; pc["sizes"][sz] += 1
    if v["label"] == "normal": continue
    a = anno.get(img, {}); pc["labels"][a.get("label", "?")] += 1
    mp = V / a["mask"] if a.get("mask") else None
    m = np.array(Image.open(mp)) if mp else None
    if m is None: continue
    if m.ndim == 3: m = m[..., 0]
    b = m > 0; c = comps(b)
    pc["rows"] += c; pc["fg"].append(int(b.sum())); pc["np"].append(b.size)
    all_rows += c; all_fg.append(int(b.sum())); all_np.append(b.size); all_sizes.append((b.shape[1], b.shape[0]))
res["visa"] = {"evaluated_cohort_all_categories": summarize(all_rows, all_fg, all_np, all_sizes),
    "per_category": {k: summarize(v["rows"], v["fg"], v["np"], list(v["sizes"].elements()), {"n_test": v["n_test"], "anomaly_label_strings": dict(v["labels"])}) for k, v in sorted(per_cat.items())}}
print("visa done", round(time.time() - t0), file=sys.stderr)

# ---------------- MVTec AD 2 Fabric ----------------
mm = json.load(open(MAN / "mvtec_fabric_manifest.json"))
M = DS / "MVTec_AD2_fabric/fabric"
rows, fg, npx, sizes = [], [], [], []; conds = collections.Counter(); objs = set()
for img, v in mm["images"].items():
    if v["split"] == "train": continue
    stem = pathlib.Path(img).stem; conds[stem.split("_", 1)[1]] += 1; objs.add(stem.split("_")[0] + v["label"])
    if v["label"] == "normal": continue
    cand = list((M / "test_public/ground_truth/bad").glob(stem + "*"))
    if not cand: continue
    b = np.array(Image.open(cand[0]).convert("L")) >= 128; c = comps(b)
    rows += c; fg.append(int(b.sum())); npx.append(b.size); sizes.append((b.shape[1], b.shape[0]))
res["mvtec_ad2_fabric"] = {"evaluated_cohort": summarize(rows, fg, npx, sizes, {"counts": mm["counts"], "capture_variants": dict(conds)})}
print("mvtec done", round(time.time() - t0), file=sys.stderr)

# ---------------- TSFabrics (no images here) ----------------
T = DS / "TSFabrics"
clusters = {r["scenario"]: r for r in csv.DictReader(open(T / "tsfabrics_alignment_pilot-main/data/frozen/tsfabrics_condition_clusters.csv"))}
ma = list(csv.DictReader(open(T / "TSFabrics_Research_Code/forensic_v2_results/mask_audit.csv")))
d = [r for r in ma if r["kind"] == "defect" and r["n_fg"] not in ("", "0")]
nfg = np.array([float(r["n_fg"]) for r in d]); ncomp = np.array([int(float(r["n_comp"])) for r in d])
bw = np.array([float(r["x1"]) - float(r["x0"]) + 1 for r in d]); bh = np.array([float(r["y1"]) - float(r["y0"]) + 1 for r in d])
single = ncomp == 1
lab = collections.Counter(r["Label_num"] for r in d)
p5 = {}
for f in sorted((FP / "repository/study/results_p5/tsfabrics/full").glob("C*__dino+wrn.json")):
    j = json.load(open(f)); u = j["unit"]
    dp = np.array([im["defect_px"] for im in j["images"] if im["defect"]])
    p5[u] = {"frames": len(j["images"]), "defective": int(len(dp)), "normal_or_cutline": int(len(j["images"]) - len(dp)),
             "defect_px_median": float(np.median(dp)) if len(dp) else None, "defect_px_p90": float(np.percentile(dp, 90)) if len(dp) else None,
             "pooled_fg_share_defective": float(dp.sum() / (len(dp) * 800 * 640)) if len(dp) else None,
             "bank_scenarios": j["banks"]["wrn50"]["bank_scenarios"],
             "bank_condition_groups": sorted(set(clusters[s]["condition_group"] for s in j["banks"]["wrn50"]["bank_scenarios"]))}
q = lambda v: {k: float(np.percentile(v, p)) for k, p in [("min", 0), ("p10", 10), ("median", 50), ("p90", 90), ("max", 100)]}
res["tsfabrics"] = {
  "source_note": "full-release mask audit from the author's Kaggle forensic run (2026-09-24), file mask_audit.csv; images not on this machine",
  "release_defect_masks_nonempty": int(len(d)), "label_counts_of_masked_frames": dict(sorted(lab.items())),
  "mask_foreground_px": q(nfg), "components_per_mask": q(ncomp),
  "single_component_masks": {"n": int(single.sum()), "bbox_w": q(bw[single]), "bbox_h": q(bh[single]),
      "elongation_bbox": q(np.maximum(bw, bh)[single] / np.maximum(1, np.minimum(bw, bh)[single])),
      "share_longer_than_256": float(np.mean(np.maximum(bw, bh)[single] > WIN))},
  "union_bbox_all_masks_longer_than_256_share": float(np.mean(np.maximum(bw, bh) > WIN)),
  "condition_structure": {s: {k: r[k] for k in ("texture", "cluster", "condition_group", "readme_speed", "readme_illum", "defect_frames")} for s, r in clusters.items()},
  "p5_cohort_per_cluster": p5,
}
(OUT / "dataset_audit.json").write_text(json.dumps(res, indent=1, default=lambda o: dict(o)))
print("all done", round(time.time() - t0), file=sys.stderr)
