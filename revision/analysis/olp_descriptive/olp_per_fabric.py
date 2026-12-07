"""OLP descriptive table and figure (added 7 Dec 2026 after the registered analysis; no new inference).
Reads only the validated outputs in results/olp/full and the registered analysis.json. Computes, per fabric and scorer,
the fit-averaged fabric-pooled pixel AP for R1 and R2 with the frozen functions (olp_analyze.load_fabrics,
rev_core.ap_from_hist), checks that AP(R2) - AP(R1) equals the registered per-fabric contrast, counts scans, pairs and
faulty pairs from the unit records, and draws the per-fabric contrast figure.
Usage: python3 analysis/olp_descriptive/olp_per_fabric.py   (from the revision folder)"""
import json, sys, csv
from pathlib import Path
import numpy as np
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / 'code'))
import olp_core as O, rev_core as R, olp_analyze as A  # noqa: E402
OUT = Path(__file__).resolve().parent
od = WS / 'results' / 'olp' / 'full'
reg = json.loads((od / 'analysis.json').read_text())
inv = {p.stem: None for p in od.glob('Textile_*.npz')}
for s in inv:
    inv[s] = json.loads((od / f'{s}.json').read_text())['arms']
fabrics, hd, names = A.load_fabrics(od, inv)
nf = len(O.OLP_FITS)
rows, maxdiff = [], 0.0
for f in sorted(fabrics, key=lambda x: int(x.split('_')[1])):
    h = fabrics[f]
    r = {'fabric': f, 'scans': len(names[f])}
    imgs = [json.loads((od / f'{f}__{s}.json').read_text())['images'] for s in names[f]]
    r['pairs'] = sum(len(i) for i in imgs); r['faulty_pairs'] = sum(bool(x['defect']) for i in imgs for x in i)
    for sc in ('patchcore', 'gauss'):
        for lay in ('R1', 'R2'):
            r[f'{sc}_{lay}_AP'] = float(np.mean([R.ap_from_hist(h[f'{sc}|{lay}|f{i}'][0].sum(0), h[f'{sc}|{lay}|f{i}'][1].sum(0))[0] for i in range(nf)]))
        r[f'{sc}_R2-R1'] = r[f'{sc}_R2_AP'] - r[f'{sc}_R1_AP']
        d = abs(r[f'{sc}_R2-R1'] - reg[f'{sc}|R2-R1']['per_fabric'][f]); maxdiff = max(maxdiff, d)
    rows.append(r)
assert maxdiff < 1e-12, maxdiff
mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k.endswith('AP')}
with open(OUT / 'olp_per_fabric.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary = {'source': 'results/olp/full (validated, 77 scans) + analysis.json', 'check_max_abs_diff_vs_registered': maxdiff,
           'totals': {'fabrics': len(rows), 'scans': sum(r['scans'] for r in rows), 'pairs': sum(r['pairs'] for r in rows),
                      'faulty_pairs': sum(r['faulty_pairs'] for r in rows)},
           'mean_over_fabrics_AP': mean, 'per_fabric': rows}
(OUT / 'olp_per_fabric.json').write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ('check_max_abs_diff_vs_registered', 'totals', 'mean_over_fabrics_AP')}, indent=1))

# Figure: per-fabric R2 - R1, both scorers, with the registered mean and two-stage interval.
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, str(WS.parent / 'Final Package' / 'repository' / 'study' / 'code'))
import figstyle as S; S.apply()
order = sorted(rows, key=lambda r: r['patchcore_R2-R1'])
fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.DOUBLE, 4.2), gridspec_kw={'width_ratios': [1.4, 1], 'wspace': 0.35})
MK = {'patchcore': 'o', 'gauss': '^'}
ax.axvspan(-0.01, 0.01, color=S.BAND, zorder=0, lw=0); ax.axvline(0, color=S.INK2, lw=0.7)
for k, sc in enumerate(('patchcore', 'gauss')):
    y = np.arange(len(order)) + (k - 0.5) * 0.28
    ax.scatter([r[f'{sc}_R2-R1'] for r in order], y, s=16, marker=MK[sc], color=S.DET[sc], edgecolor=S.INK, lw=0.4, zorder=3)
    est = reg[f'{sc}|R2-R1']['estimate']; lo, hi = reg[f'{sc}|R2-R1']['ci95_two_stage_fabrics_then_stratified_scans_then_fits']
    yy = len(order) + 0.6 + k * 0.5
    ax.plot([lo, hi], [yy, yy], color=S.DET[sc], lw=1.6, solid_capstyle='butt'); ax.plot(est, yy, MK[sc], ms=5.5, color=S.DET[sc], mec=S.INK, mew=0.7)
ax.set_yticks(list(range(len(order))) + [len(order) + 0.85])
ax.set_yticklabels([r['fabric'].replace('Textile_', 'Textile ') for r in order] + ['Mean of 21\n(95% interval)'])
ax.invert_yaxis(); ax.grid(axis='x'); ax.tick_params(axis='y', length=0)
ax.set_xlabel('Tiled minus full frame, fabric-pooled pixel AP (R2 − R1)')
ax.set_title('(a)  Per fabric, mean of 3 bank fits')
for sc in ('patchcore', 'gauss'):
    bx.scatter([r[f'{sc}_R1_AP'] for r in rows], [r[f'{sc}_R2_AP'] for r in rows], s=16, marker=MK[sc], color=S.DET[sc], edgecolor=S.INK, lw=0.4, zorder=3)
lim = [0, 1.0]; bx.plot(lim, lim, color=S.INK2, lw=0.7); bx.set_xlim(lim); bx.set_ylim(lim); bx.set_aspect('equal')
bx.set_xlabel('Full frame (R1) pixel AP'); bx.set_ylabel('Tiled (R2) pixel AP'); bx.set_title('(b)  AP per fabric'); bx.grid()
h = [Line2D([], [], color=S.DET[s], marker=MK[s], lw=0, ms=5, mec=S.INK, mew=0.5, label=S.DET_NAME[s]) for s in ('patchcore', 'gauss')]
h.append(plt.Rectangle((0, 0), 1, 1, color=S.BAND, label='|effect| < 0.01'))
fig.legend(handles=h, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.03))
S.save(fig, OUT / 'figO_olp_per_fabric')
