"""RAW-FABRID: which whole frames are eligible normal context for full-frame / large-window banks.

A frame is eligible normal material only if (a) the publisher metadata flags it has_defect=False, (b) no mask file
with its name exists in the release, and (c) no released patch of it sits in test/defect. Every released train/good
reference tile is mapped to its parent frame and the parent is checked. Writes analysis/rawfabrid_source_frames.json
with the SHA-256 of every eligible frame (hash of the PNG bytes in the publisher archive).
"""
import zipfile, io, csv, json, hashlib, pathlib, collections
FP = pathlib.Path(__file__).resolve().parents[2] / "Final Package"
z = zipfile.ZipFile(FP / "datasets/RAW_FABRID.zip")
names = z.namelist()
meta = {r["filename"]: r for r in csv.DictReader(io.StringIO(z.read("RAW_FABRID/RAW_FABRID_HighRes_Metadata.csv").decode()))}
masks = {n.split("/")[-1] for n in names if n.startswith("RAW_FABRID/masks/") and n.endswith(".png")}
images = {n.split("/")[-1]: n for n in names if n.startswith("RAW_FABRID/images/") and n.endswith(".png")}
parent = lambda tile: tile.rsplit("_", 2)[0] + ".png"
test_defect_parents = {parent(n.split("/")[-1]) for n in names if n.startswith("RAW_FABRID/MVTec/test/defect/") and n.endswith(".png")}
train_good = [n.split("/")[-1] for n in names if n.startswith("RAW_FABRID/MVTec/train/good/") and n.endswith(".png")]
test_good = [n.split("/")[-1] for n in names if n.startswith("RAW_FABRID/MVTec/test/good/") and n.endswith(".png")]
out = {"rule": __doc__.strip().splitlines()[2:5], "frames": {}, "problems": []}
for fn, path in sorted(images.items()):
    m = meta.get(fn)
    flag_clean = m is not None and m["has_defect"] == "False"
    eligible = flag_clean and fn not in masks and fn not in test_defect_parents
    if flag_clean and not eligible:
        out["problems"].append({"frame": fn, "has_mask": fn in masks, "has_test_defect_patch": fn in test_defect_parents})
    if eligible:
        out["frames"][fn] = {"roll": m["roll_id"], "sha256": hashlib.sha256(z.read(path)).hexdigest()}
tg_par = collections.Counter(parent(t) for t in train_good)
bad_tiles = sorted(t for t in train_good if parent(t) not in out["frames"])
out["n_images"] = len(images); out["n_eligible_clean_frames"] = len(out["frames"])
out["eligible_per_roll"] = dict(sorted(collections.Counter(v["roll"] for v in out["frames"].values()).items()))
out["train_good_tiles"] = len(train_good); out["train_good_parents"] = len(tg_par)
out["train_good_tiles_with_ineligible_parent"] = len(bad_tiles); out["examples_ineligible"] = bad_tiles[:10]
out["test_good_tiles_from_eligible_frames"] = sum(parent(t) in out["frames"] for t in test_good)
# Protocol 5 / Protocol 1 reference tiles (manifest) and E2 source frames
man = json.load(open(FP / "repository/study/manifests/rawfabrid_manifest.json"))
p5 = [x["patch_name"] for r in man["rolls"].values() for x in r["refs"]]
out["p5_reference_tiles_with_ineligible_parent"] = sum(parent(t) not in out["frames"] for t in p5)
pathlib.Path(__file__).resolve().parents[1].joinpath("analysis/rawfabrid_source_frames.json").write_text(json.dumps(out, indent=1))
print({k: v for k, v in out.items() if k not in ("frames",)})
