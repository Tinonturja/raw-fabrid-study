"""Descriptive summary of the unregistered PatchCore baseline, phase 2 (DESIGN.md): RAW-FABRID (7 rolls) and AITEX.
RAW-FABRID: per-roll pixel AP / image AUROC, mean over rolls, roll bootstrap of A_tiled - A_default (2,000, seed 13017).
AITEX (one pooled unit): strip bootstrap of A_tiled - A_default pooled AP (p5_core.bootstrap_counts, 2,000, seed 13017).
Context: Q1 PatchCore-style R1/R2 pooled pixel AP per unit (mean over the 5 Q1 fits, results/q1/full)."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent / 'Final Package' / 'repository' / 'study' / 'code'))
import p5_core as C  # noqa: E402  (frozen, read-only)

BASE = HERE / 'results_rf_aitex' / 'patchcore_baseline' / 'full'
Q1 = WS / 'results' / 'q1' / 'full'
ROLLS = [f'Rollo{i}A' for i in range(1, 8)]


def q1_ap(name):
    z = np.load(Q1 / f'{name}.npz')
    out = {}
    for reg in ('R1', 'R2'):
        aps = []
        for f in range(5):
            k = f'patchcore|{reg}|f{f}'
            b = z[k + '|bins'].astype(np.int64)
            aps.append(C.ap_from_hist(np.bincount(b, z[k + '|tot']), np.bincount(b, z[k + '|pos'])))
        out[reg] = float(np.mean(aps))
    return out


def unit(name):
    j = json.loads((BASE / f'{name}.json').read_text())
    r = {a: j['results'][a] for a in ('A_default', 'A_tiled')}
    r['q1_patchcore_fit_mean_ap'] = q1_ap(name)
    r['n_images'] = len(j['images'])
    r['n_defect'] = sum(i['defect'] for i in j['images'])
    return r


rows = {u: unit(f'rawfabrid__{u}') for u in ROLLS}
d = np.array([rows[u]['A_tiled']['pixel_ap'] - rows[u]['A_default']['pixel_ap'] for u in ROLLS])
boot = d[np.random.default_rng(13017).integers(0, 7, (2000, 7))].mean(1)
rf = {'per_roll': rows,
      'mean': {a: {m: float(np.mean([rows[u][a][m] for u in ROLLS])) for m in ('pixel_ap', 'image_auroc')}
               for a in ('A_default', 'A_tiled')},
      'mean_q1_patchcore_ap': {g: float(np.mean([rows[u]['q1_patchcore_fit_mean_ap'][g] for u in ROLLS])) for g in ('R1', 'R2')},
      'tiled_minus_default_ap': {'mean': float(d.mean()), 'ci95_roll_bootstrap': C.percentile_ci(boot),
                                 'rolls_positive': int((d > 0).sum()), 'n': 7}}

ax = unit('aitex__aitex')
z = np.load(BASE / 'aitex__aitex.npz')
W = C.bootstrap_counts(z['A_tiled|img_tot'].shape[0])
bd = C.boot_ap_diff(z['A_tiled|img_tot'], z['A_tiled|img_pos'], z['A_default|img_tot'], z['A_default|img_pos'], W)
ax['tiled_minus_default_ap'] = {'estimate': ax['A_tiled']['pixel_ap'] - ax['A_default']['pixel_ap'],
                                'ci95_strip_bootstrap': C.percentile_ci(bd)}
out = {'note': 'unregistered comparison; descriptive only', 'rawfabrid': rf, 'aitex': ax}
(HERE / 'rf_aitex_baseline_summary.json').write_text(json.dumps(out, indent=1, default=float))
print(f"{'roll':8} {'def AP':>7} {'til AP':>7} {'def AUC':>7} {'til AUC':>7} {'Q1 R1':>7} {'Q1 R2':>7}")
for u in ROLLS + ['aitex']:
    r = rows.get(u, ax)
    print(f"{u:8} {r['A_default']['pixel_ap']:7.3f} {r['A_tiled']['pixel_ap']:7.3f} {r['A_default']['image_auroc']:7.3f} "
          f"{r['A_tiled']['image_auroc']:7.3f} {r['q1_patchcore_fit_mean_ap']['R1']:7.3f} {r['q1_patchcore_fit_mean_ap']['R2']:7.3f}")
print(json.dumps({k: rf[k] for k in ('mean', 'mean_q1_patchcore_ap', 'tiled_minus_default_ap')}, default=float))
print(json.dumps(ax['tiled_minus_default_ap'], default=float))
