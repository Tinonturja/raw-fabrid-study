"""EXPLORATORY, POST HOC, NOT REGISTERED. Kaggle CPU job: scope metrics (scope_metrics.py) for every defective test
image of the Q1 TSFabrics part C cohorts (ids from the saved part C jsons). Reads masks and images only; no model."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_tsfabrics_run as T    # noqa: E402  (frozen, read-only)
import scope_metrics as SM      # noqa: E402

H, W = 640, 800
here = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
root = T.find_root()
cov = SM.interior_cover(H, W); tiles = SM.grid(H, W)
need = {}
recs = {}
for c in ['C1', 'C2', 'C4', 'C5', 'C6', 'C7', 'C9']:
    j = json.loads((here / f'{c}.json').read_text())
    recs[c] = [r for r in j['images'] if r['kind'] == 'defect']
    for r in recs[c]:
        need.setdefault(r['id'].split('/')[0], None)
idx = {s: T.index_scenario(root, s) for s in need}
rows = []
for c, rr in recs.items():
    for r in rr:
        s, i = r['id'].split('/'); i = int(i)
        m = T.gray_mask(idx[s][2]['defect'][i], (H, W))
        assert int(m.sum()) == r['defect_px'], (r['id'], int(m.sum()), r['defect_px'])
        g = np.asarray(T.rgb(idx[s][1][i]).convert('L'))
        d = SM.image_metrics(m, g, cov, tiles); d.update(dataset='tsfabrics', unit=c, id=r['id'])
        rows.append(d)
    print(c, len(rr), flush=True)
(out / 'tsf_scope_metrics.json').write_text(json.dumps(rows, indent=1))
print('DONE', len(rows))
