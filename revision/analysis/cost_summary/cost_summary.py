"""Cost of tiled (R2) against full-frame (R1) inspection, collected from timings already recorded by the frozen runs
(added 7 Dec 2026; descriptive; nothing re-run). Sources:
 1. OLP production run (Kaggle T4): per-image layout_seconds in results/olp/full/Textile_*.json. Each layout's time is
    feature extraction plus scoring against 3 bank fits x 2 scorers (PatchCore-style, Gaussian), 2448 x 2050 frames.
 2. Q4 RAW-FABRID (Mac M1, MPS): bank build seconds (build_s) per bank geometry in results/q4/full/rawfabrid__*.json.
 3. E2 (Mac M1, MPS): per-frame feature and per-bank scoring times, P5 repo logs/e2_analysis.log lines 21-24 (copied).
Usage: python3 analysis/cost_summary/cost_summary.py   (from the revision folder)"""
import glob, json, statistics as st
from pathlib import Path
WS = Path(__file__).resolve().parents[2]
q = lambda a: [round(x, 3) for x in st.quantiles(a, n=4)]
r1, r2, dev = [], [], set()
for f in sorted(glob.glob(str(WS / 'results/olp/full/Textile_*.json'))):
    d = json.loads(Path(f).read_text()); dev.add(d['accelerator'].get('name'))
    for i in d['images']:
        r1.append(i['layout_seconds']['R1']); r2.append(i['layout_seconds']['R2'])
olp = {'device': sorted(dev), 'images': len(r1), 'R1_s_per_image_quartiles': q(r1), 'R2_s_per_image_quartiles': q(r2),
       'R1_total_h': sum(r1) / 3600, 'R2_total_h': sum(r2) / 3600, 'R2_over_R1_total': sum(r2) / sum(r1),
       'covers': 'features + 3 fits x 2 scorers per layout, per image'}
banks = {}
for fam in ('wrn50', 'dino'):
    b = {}
    for f in glob.glob(str(WS / f'results/q4/full/rawfabrid__*__{fam}.json')):
        for k, v in json.loads(Path(f).read_text())['banks'].items():
            b.setdefault(k.split('_f')[0], []).append(v['build_s'])
    banks[fam] = {k: {'n': len(v), 'median_s': st.median(v), 'min_s': min(v), 'max_s': max(v)} for k, v in sorted(b.items())}
e2 = {'source': 'Final Package/repository/study/logs/e2_analysis.log lines 21-24 (RAW-FABRID, Mac M1)',
      'DINOv2': {'R1_features_s': 3.84, 'R2_features_s': 1.29, 'R1_scoring_s_per_bank': 0.12, 'R2_scoring_s_per_bank': 0.15},
      'WRN50': {'R1_features_s': 1.19, 'R2_features_s': 1.15, 'R1_scoring_s_per_bank': 1.25, 'R2_scoring_s_per_bank': 1.30}}
out = {'olp_kaggle_t4': olp, 'q4_rawfabrid_bank_build_mac': banks, 'e2_rawfabrid_mac': e2}
(Path(__file__).parent / 'cost_summary.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
