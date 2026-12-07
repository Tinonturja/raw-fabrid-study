"""Build the compute report from the training-only timing runs (results/*/timing/*.json and logs).
Projection = for each unit: bank builds (measured on the timed unit, applied to every unit of that dataset) plus
test images x measured seconds per image (timed on normal training frames of the same size), summed.
The Mac was under memory pressure during timing (Linux VM resident, swap nearly full), so figures are pessimistic."""
import json, pathlib, statistics as st

WS = pathlib.Path(__file__).resolve().parents[1]
N_TEST = {'rawfabrid': {'Rollo1A': 28, 'Rollo2A': 33, 'Rollo3A': 9, 'Rollo4A': 87, 'Rollo5A': 17, 'Rollo6A': 38, 'Rollo7A': 43},
          'aitex': {'aitex': 134}}
rows, proj = [], {}
for js in sorted((WS / 'results').glob('*/timing/*.json')):
    m = json.loads(js.read_text())
    if 'question' not in m or m['question'] == 'Q3':   # inventory reports; Q3 is projected in TIMING_REPORT.md
        continue
    q, ds = m['question'], m['dataset']
    fam = m.get('family', '')
    banks = m['banks']
    if q == 'Q2':
        build = None
        per_img = st.median(sum(v['feat_s'] + v['score_s_per_bank'] * 6 for v in r['timing'].values()) for r in m['images'])
        total_s = m['seconds'] - sum(r['seconds'] if 'seconds' in r else 0 for r in m['images'])
    else:
        build = sum(v.get('build_s', 0) for v in banks.values() if isinstance(v, dict))
        per_img = st.median(r['seconds'] for r in m['images'])
    n_units = len(N_TEST[ds])
    n_img = sum(N_TEST[ds].values())
    if q == 'Q2':
        bank_time = m['seconds'] - per_img * len(m['images'])
        hours = (bank_time + per_img * n_img) / 3600
    else:
        hours = (build * n_units + per_img * n_img) / 3600
    rows.append({'question': q, 'dataset': ds, 'family': fam, 'timed_unit': m['unit'],
                 'bank_build_s_per_unit': round(build if build is not None else bank_time, 1),
                 'median_s_per_image': round(per_img, 2), 'units': n_units, 'test_images': n_img,
                 'projected_hours': round(hours, 2), 'peak_rss_GB': round(m.get('peak_rss_bytes', 0) / 1e9, 2)})
(WS / 'timing').mkdir(exist_ok=True)
(WS / 'timing' / 'timing_measurements.json').write_text(json.dumps(rows, indent=1))
for r in rows:
    print(r)
