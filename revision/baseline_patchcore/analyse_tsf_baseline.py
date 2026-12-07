"""Descriptive summary of the unregistered PatchCore baseline on TSFabrics (DESIGN.md, Metrics).
Per-cluster pixel AP / image AUROC of A_default and A_tiled, mean over the 7 clusters, cluster bootstrap of the
A_tiled - A_default mean difference (2,000 resamples of clusters, numpy default_rng(13017)), and, for context, the
Q1 PatchCore-style R1/R2 pooled pixel AP per cluster (mean over the 5 Q1 fits) from the Kaggle part C output."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent / 'Final Package' / 'repository' / 'study' / 'code'))
import p5_core as C  # noqa: E402  (frozen, read-only)

BASE = HERE / 'results_tsf' / 'patchcore_baseline' / 'full'
Q1 = WS / 'results' / 'tsfabrics' / 'kaggle_bc_v1' / 'revision_tsfabrics' / 'C_full'
CL = ['C1', 'C2', 'C4', 'C5', 'C6', 'C7', 'C9']

rows = {}
for c in CL:
    j = json.loads((BASE / f'{c}.json').read_text())
    r = {a: j['results'][a] for a in ('A_default', 'A_tiled')}
    z = np.load(Q1 / f'{c}.npz')
    for reg in ('R1', 'R2'):
        aps = []
        for f in range(5):
            k = f'patchcore|{reg}|f{f}'
            b = z[k + '|bins'].astype(np.int64)
            aps.append(C.ap_from_hist(np.bincount(b, z[k + '|tot']), np.bincount(b, z[k + '|pos'])))
        r[f'q1_patchcore_{reg}_fit_mean_ap'] = float(np.mean(aps))
    r['n_images'] = len(j['images'])
    rows[c] = r

d = np.array([rows[c]['A_tiled']['pixel_ap'] - rows[c]['A_default']['pixel_ap'] for c in CL])
idx = np.random.default_rng(13017).integers(0, len(CL), (2000, len(CL)))
boot = d[idx].mean(1)
mean = lambda k, m: float(np.mean([rows[c][k][m] for c in CL]))
out = {'per_cluster': rows,
       'mean': {a: {m: mean(a, m) for m in ('pixel_ap', 'image_auroc')} for a in ('A_default', 'A_tiled')},
       'mean_q1_patchcore_ap': {reg: float(np.mean([rows[c][f'q1_patchcore_{reg}_fit_mean_ap'] for c in CL]))
                                for reg in ('R1', 'R2')},
       'tiled_minus_default_ap': {'mean': float(d.mean()), 'ci95_cluster_bootstrap': C.percentile_ci(boot),
                                  'clusters_positive': int((d > 0).sum()), 'n': len(CL),
                                  'note': 'descriptive only; unregistered comparison'}}
out['mean_q1_patchcore_ap'] = out['mean_q1_patchcore_ap']
(HERE / 'tsf_baseline_summary.json').write_text(json.dumps(out, indent=1, default=float))
print(f"{'cl':4} {'def AP':>7} {'til AP':>7} {'def AUC':>7} {'til AUC':>7} {'Q1 R1':>7} {'Q1 R2':>7}")
for c in CL:
    r = rows[c]
    print(f"{c:4} {r['A_default']['pixel_ap']:7.3f} {r['A_tiled']['pixel_ap']:7.3f} {r['A_default']['image_auroc']:7.3f} "
          f"{r['A_tiled']['image_auroc']:7.3f} {r['q1_patchcore_R1_fit_mean_ap']:7.3f} {r['q1_patchcore_R2_fit_mean_ap']:7.3f}")
print(json.dumps({k: out[k] for k in ('mean', 'mean_q1_patchcore_ap', 'tiled_minus_default_ap')}, indent=1, default=float))
