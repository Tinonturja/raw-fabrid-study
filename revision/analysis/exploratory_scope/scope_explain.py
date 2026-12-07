"""EXPLORATORY, POST HOC, NOT REGISTERED (written 6 Dec 2026 after all Q1 results were known).
Why is the Q1 layout contrast (R2 tiled 256 grid minus R1 native frame, WRN-50 PatchCore-style) clear on RAW-FABRID and
weak on AITEX / TSFabrics? Uses saved outputs and local masks only (no model, no scoring).
Per test image with a defect (RAW-FABRID, AITEX): defect area, share of defect pixels within D px of an internal R2 tile
boundary, whether a tile boundary cuts a defect region, and the per-image R2 - R1 AP (mean over the 5 Q1 fits).
TSFabrics masks are not on this Mac: only defect areas (from saved records) are used there."""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage, stats

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS.parent / 'Final Package' / 'repository' / 'study' / 'code'))
import p5_core as C  # noqa: E402  (frozen, read-only)
DATA = WS.parent / 'Final Package' / 'datasets'
Q1 = WS / 'results' / 'q1' / 'full'
D = 16                                    # one WRN-50 layer3 feature cell (stride 16)


def boundary_band(h, w):
    band = np.zeros((h, w), bool)
    for pos, n, ax in ((C.grid_positions(h), h, 0), (C.grid_positions(w), w, 1)):
        for p in pos[1:]:
            sl = slice(max(0, p - D), min(n, p + D))
            if ax == 0: band[sl, :] = True
            else: band[:, sl] = True
        for p in pos[:-1]:                # right/bottom edges of tiles that are not the frame edge
            e = p + C.SIDE
            if e < n:
                sl = slice(max(0, e - D), min(n, e + D))
                if ax == 0: band[sl, :] = True
                else: band[:, sl] = True
    return band


def cut_lines(h, w):
    rows = {p for p in C.grid_positions(h)[1:]} | {p + C.SIDE for p in C.grid_positions(h)[:-1] if p + C.SIDE < h}
    cols = {p for p in C.grid_positions(w)[1:]} | {p + C.SIDE for p in C.grid_positions(w)[:-1] if p + C.SIDE < w}
    return rows, cols


def per_image_ap(name):
    z = np.load(Q1 / f'{name}.npz')
    out = {}
    for lay in ('R1', 'R2'):
        aps = []
        for f in range(5):
            k = f'patchcore|{lay}|f{f}'
            b, t, p, off = (z[f'{k}|{q}'] for q in ('bins', 'tot', 'pos', 'off'))
            hs = [(b[off[i]:off[i + 1]].astype(np.int64), t[off[i]:off[i + 1]], p[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
            T, P = C.dense(hs)
            aps.append(np.atleast_1d(C.ap_from_hist(T, P)))
        out[lay] = np.nanmean(np.stack(aps), 0)
    return out


def describe(mask, band, rows, cols):
    lab, n = ndimage.label(mask)
    cut = 0
    for s in ndimage.find_objects(lab):
        if any(s[0].start < r < s[0].stop for r in rows) or any(s[1].start < c < s[1].stop for c in cols):
            cut += 1
    return {'defect_px': int(mask.sum()), 'near_border_share': float((mask & band).sum() / max(mask.sum(), 1)),
            'regions': int(n), 'regions_cut_by_tile_edge': cut}


rows_out = []
# RAW-FABRID
z = zipfile.ZipFile(DATA / 'RAW_FABRID.zip')
man = json.loads((WS.parent / 'Final Package' / 'repository' / 'study' / 'manifests' / 'rawfabrid_manifest.json').read_text())
band = boundary_band(1024, 1792); rc = cut_lines(1024, 1792)
for u in sorted(man['rolls']):
    meta = json.loads((Q1 / f'rawfabrid__{u}.json').read_text()); ap = per_image_ap(f'rawfabrid__{u}')
    for i, im in enumerate(meta['images']):
        if not im['defect']: continue
        m = np.asarray(Image.open(io.BytesIO(z.read('RAW_FABRID/masks/' + im['id']))).convert('L')) >= 128
        r = describe(m, band, *rc); r.update(dataset='rawfabrid', unit=u, id=im['id'], ap_R1=float(ap['R1'][i]), ap_R2=float(ap['R2'][i]))
        rows_out.append(r)
# AITEX
amam = json.loads((WS.parent / 'Final Package' / 'repository' / 'study' / 'manifests' / 'aitex_manifest.json').read_text())['images']
band = boundary_band(256, 4096); rc = cut_lines(256, 4096)
meta = json.loads((Q1 / 'aitex__aitex.json').read_text()); ap = per_image_ap('aitex__aitex')
for i, im in enumerate(meta['images']):
    if not im['defect']: continue
    m = C.decode_aitex([DATA / 'AITEX' / q['path'] for q in amam[im['id']]['masks']])
    r = describe(m, band, *rc); r.update(dataset='aitex', unit='aitex', id=im['id'], ap_R1=float(ap['R1'][i]), ap_R2=float(ap['R2'][i]))
    rows_out.append(r)

summary = {}
for ds in ('rawfabrid', 'aitex'):
    R = [r for r in rows_out if r['dataset'] == ds and np.isfinite(r['ap_R1']) and np.isfinite(r['ap_R2'])]
    d = np.array([r['ap_R2'] - r['ap_R1'] for r in R]); nb = np.array([r['near_border_share'] for r in R])
    area = np.array([r['defect_px'] for r in R]); cut = np.array([r['regions_cut_by_tile_edge'] > 0 for r in R])
    rho_nb = stats.spearmanr(nb, d); rho_a = stats.spearmanr(area, d)
    summary[ds] = {'n_defect_images': len(R), 'median_defect_px': float(np.median(area)),
                   'median_near_border_share': float(np.median(nb)), 'mean_near_border_share': float(nb.mean()),
                   'share_images_with_a_cut_region': float(cut.mean()),
                   'mean_image_R2_minus_R1': float(d.mean()),
                   'mean_R2_minus_R1_cut_vs_not': [float(d[cut].mean()) if cut.any() else None, float(d[~cut].mean()) if (~cut).any() else None],
                   'spearman_near_border_vs_contrast': [float(rho_nb.statistic), float(rho_nb.pvalue)],
                   'spearman_area_vs_contrast': [float(rho_a.statistic), float(rho_a.pvalue)]}
out = {'status': 'EXPLORATORY, post hoc, not registered', 'band_px': D, 'summary': summary, 'images': rows_out}
(Path(__file__).resolve().parent / 'scope_explain.json').write_text(json.dumps(out, indent=1))
print(json.dumps(summary, indent=1))
