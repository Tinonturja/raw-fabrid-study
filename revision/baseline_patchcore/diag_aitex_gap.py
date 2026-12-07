"""Diagnostic (descriptive) for the AITEX gap between anomalib PatchCore and the paper's PatchCore-style scorer.
Uses saved per-image histograms only: Q1 fit f0 (results/q1/full/aitex__aitex.npz) and the baseline npz."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; WS = HERE.parent
sys.path.insert(0, str(WS.parent / 'Final Package' / 'repository' / 'study' / 'code'))
import p5_core as C  # noqa: E402

def q1_imgs(name, arm):
    z = np.load(WS / 'results' / 'q1' / 'full' / f'{name}.npz')
    b, t, p, off = (z[f'{arm}|{k}'] for k in ('bins', 'tot', 'pos', 'off'))
    hs = [(b[off[i]:off[i+1]].astype(np.int64), t[off[i]:off[i+1]], p[off[i]:off[i+1]]) for i in range(len(off) - 1)]
    return C.dense(hs)

def stats(T, P, defect):
    pooled = C.ap_from_hist(T.sum(0), P.sum(0))
    pooled_def = C.ap_from_hist(T[defect].sum(0), P[defect].sum(0))
    per = np.atleast_1d(C.ap_from_hist(T[defect], P[defect]))
    # share of the top-scoring 0.1% of all pixels that sit in clean images, and in defect pixels
    tot = T.sum(0); cum = np.cumsum(tot[::-1]); k = np.searchsorted(cum, 0.001 * cum[-1]) + 1
    top_clean = T[~defect][:, -k:].sum() / T[:, -k:].sum()
    top_pos = P[:, -k:].sum() / T[:, -k:].sum()
    # how many images contribute 50% of the top 0.1% pixels
    share = np.sort(T[:, -k:].sum(1))[::-1]; n50 = int(np.searchsorted(np.cumsum(share), 0.5 * share.sum()) + 1)
    return {'pooled_ap': pooled, 'pooled_ap_defect_images_only': pooled_def, 'mean_per_image_ap': float(np.nanmean(per)),
            'median_per_image_ap': float(np.nanmedian(per)), 'top0.1pct_from_clean_images': float(top_clean),
            'top0.1pct_precision': float(top_pos), 'images_holding_half_of_top0.1pct': n50}

out = {}
for name, ids in (('aitex__aitex', None), ('rawfabrid__Rollo5A', None)):
    meta = json.loads((WS / 'results' / 'q1' / 'full' / f'{name}.json').read_text())
    defect = np.array([i['defect'] for i in meta['images']])
    res = {}
    for arm in ('patchcore|R1|f0', 'patchcore|R2|f0'):
        res['paper_' + arm.split('|')[1]] = stats(*q1_imgs(name, arm), defect)
    bj = json.loads((HERE / 'results_rf_aitex' / 'patchcore_baseline' / 'full' / f'{name}.json').read_text())
    assert [i['id'] for i in bj['images']] == [i['id'] for i in meta['images']]
    z = np.load(HERE / 'results_rf_aitex' / 'patchcore_baseline' / 'full' / f'{name}.npz')
    for a in ('A_default', 'A_tiled'):
        res[a] = stats(z[f'{a}|img_tot'], z[f'{a}|img_pos'], defect)
    out[name] = res
    print(name)
    for k, v in res.items():
        print(f'  {k:10}', {m: round(x, 4) if isinstance(x, float) else x for m, x in v.items()})
(HERE / 'diag_aitex_gap.json').write_text(json.dumps(out, indent=1, default=float))


def dominant(T, P, ids, defect, n=3):
    tot = T.sum(0); cum = np.cumsum(tot[::-1]); k = np.searchsorted(cum, 0.001 * cum[-1]) + 1
    top = T[:, -k:].sum(1); o = np.argsort(top)[::-1][:n]
    return [{'id': ids[i], 'defect': bool(defect[i]), 'share_of_top0.1pct': float(top[i] / top.sum()),
             'precision_in_top': float(P[i, -k:].sum() / max(T[i, -k:].sum(), 1)), 'defect_px': int(P[i].sum())} for i in o]


meta = json.loads((WS / 'results' / 'q1' / 'full' / 'aitex__aitex.json').read_text())
ids = [i['id'] for i in meta['images']]; defect = np.array([i['defect'] for i in meta['images']])
z = np.load(HERE / 'results_rf_aitex' / 'patchcore_baseline' / 'full' / 'aitex__aitex.npz')
dom = {'paper_R1': dominant(*q1_imgs('aitex__aitex', 'patchcore|R1|f0'), ids, defect)}
for a in ('A_default', 'A_tiled'):
    dom[a] = dominant(z[f'{a}|img_tot'], z[f'{a}|img_pos'], ids, defect)
# leave-one-image-out: pooled AP after dropping the single most dominant image of each method
loo = {}
for k, (T, P) in {'paper_R1': q1_imgs('aitex__aitex', 'patchcore|R1|f0'),
                  'A_default': (z['A_default|img_tot'], z['A_default|img_pos']),
                  'A_tiled': (z['A_tiled|img_tot'], z['A_tiled|img_pos'])}.items():
    loo[k] = {}
    for drop in {d['id'] for v in dom.values() for d in v[:1]}:
        m = np.array([i != drop for i in ids])
        loo[k][drop] = float(C.ap_from_hist(T[m].sum(0), P[m].sum(0)))
print(json.dumps({'dominant': dom, 'pooled_ap_without_image': loo}, indent=1))
out['aitex_dominant_images'] = dom; out['aitex_pooled_ap_without_image'] = loo
(HERE / 'diag_aitex_gap.json').write_text(json.dumps(out, indent=1, default=float))
