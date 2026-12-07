"""EXPLORATORY, POST HOC, NOT REGISTERED. Tests of the two TSFabrics explanations, using scope_metrics.py outputs
(tsf_scope_metrics.json from Kaggle; rf_aitex_scope_metrics.json local) and saved Q1 per-image histograms
(WRN-50 PatchCore-style, mean of the 5 fits).
 (1) Overlap: exposed (near-edge, not covered by another tile's interior) share of defect pixels and region cut rate per
     dataset; geometric exposed share of the whole frame with and without counting overlap cover; within-TSFabrics
     relation of per-image R2 - R1 with exposed share.
 (2) Scale: per-image R1 AP versus defect area and contrast; C2/C9 versus the other clusters."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent; WS = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(WS.parent / 'Final Package' / 'repository' / 'study' / 'code'))
import scope_metrics as SM  # noqa: E402
import p5_core as C         # noqa: E402

def per_image_ap(npz, n):
    out = {}
    for lay in ('R1', 'R2'):
        aps = []
        for f in range(5):
            k = f'patchcore|{lay}|f{f}'
            b, t, p, off = (npz[f'{k}|{q}'] for q in ('bins', 'tot', 'pos', 'off'))
            hs = [(b[off[i]:off[i + 1]].astype(np.int64), t[off[i]:off[i + 1]], p[off[i]:off[i + 1]]) for i in range(n)]
            T, P = C.dense(hs); aps.append(np.atleast_1d(C.ap_from_hist(T, P)))
        with np.errstate(all='ignore'):
            out[lay] = np.nanmean(np.stack(aps), 0)
    return out

rows = json.loads((HERE / 'tsf_scope_metrics.json').read_text()) + json.loads((HERE / 'rf_aitex_scope_metrics.json').read_text())
ap = {}
TSF = WS / 'results' / 'tsfabrics' / 'kaggle_bc_v1' / 'revision_tsfabrics' / 'C_full'
for c in ['C1', 'C2', 'C4', 'C5', 'C6', 'C7', 'C9']:
    j = json.loads((TSF / f'{c}.json').read_text()); a = per_image_ap(np.load(TSF / f'{c}.npz'), len(j['images']))
    for i, r in enumerate(j['images']): ap[('tsfabrics', r['id'])] = (a['R1'][i], a['R2'][i])
for name, ds in [(f'rawfabrid__Rollo{k}A', 'rawfabrid') for k in range(1, 8)] + [('aitex__aitex', 'aitex')]:
    j = json.loads((WS / 'results' / 'q1' / 'full' / f'{name}.json').read_text())
    a = per_image_ap(np.load(WS / 'results' / 'q1' / 'full' / f'{name}.npz'), len(j['images']))
    for i, r in enumerate(j['images']): ap[(ds, r['id'])] = (a['R1'][i], a['R2'][i])
for r in rows:
    r['ap_R1'], r['ap_R2'] = (float(x) for x in ap[(r['dataset'], r['id'])])
rows = [r for r in rows if np.isfinite(r['ap_R1']) and np.isfinite(r['ap_R2'])]

res = {'status': 'EXPLORATORY, post hoc, not registered', 'band_px': SM.D}
# (1) overlap
geo = {}
for ds, (h, w) in {'tsfabrics': (640, 800), 'rawfabrid': (1024, 1792), 'aitex': (256, 4096)}.items():
    cov = SM.interior_cover(h, w)
    hard = np.ones((h, w), bool)
    for y, x in SM.grid(h, w):                       # union of every tile's own interior, overlap ignored per tile
        pass
    # exposure if every tile edge were a hard cut (no rescue by overlapping neighbours): pixels within D of any internal edge
    band = np.zeros((h, w), bool)
    for y, x in SM.grid(h, w):
        for e, n, ax in ((y, h, 0), (y + SM.SIDE, h, 0), (x, w, 1), (x + SM.SIDE, w, 1)):
            if 0 < e < n:
                sl = slice(max(0, e - SM.D), min(n, e + SM.D))
                if ax == 0: band[sl, :] = True
                else: band[:, sl] = True
    geo[ds] = {'tiles': len(SM.grid(h, w)), 'frame_exposed_share_with_overlap': float((~cov).mean()),
               'frame_edge_band_share_if_no_overlap_rescue': float(band.mean())}
res['frame_geometry'] = geo
per_ds = {}
for ds in ('rawfabrid', 'aitex', 'tsfabrics'):
    R = [r for r in rows if r['dataset'] == ds]
    d = np.array([r['ap_R2'] - r['ap_R1'] for r in R]); ex = np.array([r['exposed_share'] for r in R])
    cut = np.array([r['regions_cut'] > 0 for r in R]); area = np.array([r['defect_px'] for r in R])
    rho = stats.spearmanr(ex, d)
    # partial (rank) given area
    rd, rx, ra = stats.rankdata(d), stats.rankdata(ex), stats.rankdata(area); X = np.c_[np.ones(len(ra)), ra]
    res_d = rd - X @ np.linalg.lstsq(X, rd, rcond=None)[0]; res_x = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    per_ds[ds] = {'n_defect_images': len(R), 'median_defect_px': float(np.median(area)),
                  'mean_exposed_share': float(ex.mean()), 'share_images_with_cut_region': float(cut.mean()),
                  'mean_image_R2_minus_R1': float(d.mean()),
                  'mean_R2_minus_R1_cut_vs_not': [float(d[cut].mean()) if cut.any() else None, float(d[~cut].mean()) if (~cut).any() else None],
                  'n_cut_vs_not': [int(cut.sum()), int((~cut).sum())],
                  'spearman_exposed_vs_R2_minus_R1': [float(rho.statistic), float(rho.pvalue)],
                  'partial_rank_corr_given_area': float(np.corrcoef(res_d, res_x)[0, 1])}
res['per_dataset'] = per_ds
# (2) scale, TSFabrics
R = [r for r in rows if r['dataset'] == 'tsfabrics']
clusters = sorted({r['unit'] for r in R})
res['tsf_per_cluster'] = {c: {'n': sum(r['unit'] == c for r in R),
                              'median_defect_px': float(np.median([r['defect_px'] for r in R if r['unit'] == c])),
                              'median_largest_region_px': float(np.median([r['largest_region_px'] for r in R if r['unit'] == c])),
                              'median_contrast': float(np.median([r['contrast'] for r in R if r['unit'] == c])),
                              'mean_image_ap_R1': float(np.mean([r['ap_R1'] for r in R if r['unit'] == c])),
                              'mean_image_ap_R2': float(np.mean([r['ap_R2'] for r in R if r['unit'] == c])),
                              'mean_exposed_share': float(np.mean([r['exposed_share'] for r in R if r['unit'] == c]))} for c in clusters}
a1 = np.array([r['ap_R1'] for r in R]); la = np.log10([max(r['defect_px'], 1) for r in R]); con = np.array([r['contrast'] for r in R])
res['tsf_image_level'] = {'spearman_R1ap_vs_log_area': [float(x) for x in stats.spearmanr(la, a1)],
                          'spearman_R1ap_vs_contrast': [float(x) for x in stats.spearmanr(con, a1)],
                          'spearman_area_vs_contrast': [float(x) for x in stats.spearmanr(la, con)]}
# within the other clusters, are large defects also hard? (C2/C9-sized defects outside C2/C9)
big = np.array([r['defect_px'] >= 6000 for r in R]); c29 = np.array([r['unit'] in ('C2', 'C9') for r in R])
lowc = con < np.median(con)
res['tsf_large_defects'] = {'threshold_px': 6000,
    'mean_R1ap_large_in_C2C9': float(a1[big & c29].mean()) if (big & c29).any() else None, 'n_large_in_C2C9': int((big & c29).sum()),
    'mean_R1ap_large_elsewhere': float(a1[big & ~c29].mean()) if (big & ~c29).any() else None, 'n_large_elsewhere': int((big & ~c29).sum()),
    'mean_R1ap_large_low_contrast': float(a1[big & lowc].mean()) if (big & lowc).any() else None, 'n_large_low_contrast': int((big & lowc).sum()),
    'mean_R1ap_large_high_contrast': float(a1[big & ~lowc].mean()) if (big & ~lowc).any() else None, 'n_large_high_contrast': int((big & ~lowc).sum()),
    'contrast_median_all': float(np.median(con))}
(HERE / 'scope_test.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
