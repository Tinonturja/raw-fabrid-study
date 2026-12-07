"""Mac-Kaggle numerical agreement on training inputs (OLP timing fold, `olp_run.py --timing --dump`).

Usage: python code/olp_agree.py MAC_DIR KAGGLE_DIR [--out results/olp_agree/agreement.json]
Each DIR holds Textile_8__1.npz/.json (histograms, metadata) and Textile_8__1__agree.npz from the same code, seeds,
weights and images. Compares: image hashes and window plan (must be identical), candidate features, Gaussian mean,
coreset selection (same candidate indices), score fields of every arm and image (at stride 4), and the binned
histograms that the AP is computed from. Reports numbers; the acceptance rule is protocol section 12.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

STEM = 'Textile_8__1'


def rank(x):
    o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mac'); ap.add_argument('kaggle'); ap.add_argument('--out')
    a = ap.parse_args()
    A, B = Path(a.mac), Path(a.kaggle)
    ma, mb = (json.loads((d / f'{STEM}.json').read_text()) for d in (A, B))
    da, db = (np.load(d / f'{STEM}__agree.npz') for d in (A, B))
    ha, hb = (np.load(d / f'{STEM}.npz') for d in (A, B))
    out = {'platforms': {k: m['accelerator'] for k, m in (('mac', ma), ('kaggle', mb))}}
    out['same_images'] = [r['image_sha256'] for r in ma['images']] == [r['image_sha256'] for r in mb['images']]
    out['same_window_plan'] = all(ma['banks'][k]['sources'] == mb['banks'][k]['sources'] and ma['banks'][k]['stream_states'] ==
                                  mb['banks'][k]['stream_states'] for k in ma['banks'] if k in mb['banks'])
    pa, pb = ma['provenance'], mb['provenance']
    out['same_weights'] = pa['weights_sha256'].get('wide_resnet50_2-95faca4d.pth') == \
        pb['weights_sha256'].get('wide_resnet50_2-95faca4d.pth')
    code_keys = ('olp_core.py', 'olp_run.py', 'rev_core.py', 'rev_run.py', 'p5_core.py', 'p5_models.py')
    out['same_code'] = all(pa['code_sha256'].get(k) == pb['code_sha256'].get(k) for k in code_keys)
    out['fits'] = {}
    for kc in sorted(x for x in da.files if x.endswith('|coreset_index') and x in db.files):
        f = kc.split('|')[0]
        Xa, Xb = da[f'{f}|X_every64'].astype(np.float32), db[f'{f}|X_every64'].astype(np.float32)
        d = np.abs(Xa - Xb)
        sa, sb = da[kc], db[kc]
        out['fits'][f] = {
            'candidates_every64': {'n': int(len(Xa)), 'max_abs_diff': float(d.max()), 'median_abs_diff': float(np.median(d)),
                                   'max_abs_value': float(np.abs(Xa).max()),
                                   'rel_l2': float(np.linalg.norm(Xa - Xb) / np.linalg.norm(Xa)),
                                   'identical_fraction': float((Xa == Xb).mean())},
            'gauss_mean_rel_l2': float(np.linalg.norm(da[f'{f}|mu'] - db[f'{f}|mu']) / np.linalg.norm(da[f'{f}|mu'])),
            'coreset': {'k': int(len(sa)), 'same_first_index': bool(sa[0] == sb[0]),
                        'common_prefix': int(np.argmax(sa != sb)) if (sa != sb).any() else int(len(sa)),
                        'jaccard': float(len(set(sa) & set(sb)) / len(set(sa) | set(sb)))}}
    out['same_bank_sha256'] = {k: ma['banks'][k]['bank_sha256'] == mb['banks'][k]['bank_sha256']
                               for k in ma['banks'] if k in mb['banks']}
    fields = {}
    for key in sorted(x for x in da.files if x.startswith('field|') and x in db.files):
        fa, fb = da[key].ravel().astype(np.float64), db[key].ravel().astype(np.float64)
        fields[key] = {'pearson': float(np.corrcoef(fa, fb)[0, 1]),
                       'spearman': float(np.corrcoef(rank(fa), rank(fb))[0, 1]),
                       'median_rel_diff': float(np.median(np.abs(fa - fb) / np.maximum(np.abs(fa), 1e-12))),
                       'p99_rel_diff': float(np.percentile(np.abs(fa - fb) / np.maximum(np.abs(fa), 1e-12), 99)),
                       'max_rel_diff': float((np.abs(fa - fb) / np.maximum(np.abs(fa), 1e-12)).max())}
    out['fields'] = fields
    out['fields_min_spearman'] = min(v['spearman'] for v in fields.values())
    out['fields_max_p99_rel_diff'] = max(v['p99_rel_diff'] for v in fields.values())
    hist = {}
    for arm in sorted({f.rsplit('|', 1)[0] for f in ha.files} & {f.rsplit('|', 1)[0] for f in hb.files}):
        ta = np.bincount(ha[f'{arm}|bins'], weights=ha[f'{arm}|tot'])
        tb = np.bincount(hb[f'{arm}|bins'], weights=hb[f'{arm}|tot'])
        n = max(len(ta), len(tb)); ta = np.pad(ta, (0, n - len(ta))); tb = np.pad(tb, (0, n - len(tb)))
        ca, cb = np.cumsum(ta) / ta.sum(), np.cumsum(tb) / tb.sum()
        hist[arm] = {'pixels_in_same_bin_upper_bound': float(np.minimum(ta, tb).sum() / ta.sum()),
                     'ks_distance': float(np.abs(ca - cb).max()), 'bins_in_use': int((ta > 0).sum())}
    out['histograms'] = hist
    txt = json.dumps(out, indent=1)
    print(txt)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)


if __name__ == '__main__':
    main()
