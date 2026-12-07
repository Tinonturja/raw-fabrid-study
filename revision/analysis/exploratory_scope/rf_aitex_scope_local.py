"""EXPLORATORY, POST HOC, NOT REGISTERED. scope_metrics.py for RAW-FABRID and AITEX defective test images (local masks
and images, hash-checked against the frozen manifests). No model."""
import hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent; WS = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(WS.parent / 'Final Package' / 'repository' / 'study' / 'code'))
import scope_metrics as SM   # noqa: E402
import p5_core as C          # noqa: E402
STUDY = WS.parent / 'Final Package' / 'repository' / 'study'; DATA = WS.parent / 'Final Package' / 'datasets'
sha = lambda b: hashlib.sha256(b).hexdigest()
rows = []
z = zipfile.ZipFile(DATA / 'RAW_FABRID.zip'); man = json.loads((STUDY / 'manifests' / 'rawfabrid_manifest.json').read_text())
cov = SM.interior_cover(1024, 1792); tiles = SM.grid(1024, 1792)
for u in sorted(man['rolls']):
    for f, q in sorted(man['rolls'][u]['frames'].items()):
        if not q['defect']: continue
        bi, bm = z.read('RAW_FABRID/images/' + f), z.read('RAW_FABRID/masks/' + f)
        assert sha(bi) == q['image_sha256'] and sha(bm) == q['mask_sha256'], f
        m = np.asarray(Image.open(io.BytesIO(bm)).convert('L')) >= 128
        g = np.asarray(Image.open(io.BytesIO(bi)).convert('L'))
        d = SM.image_metrics(m, g, cov, tiles); d.update(dataset='rawfabrid', unit=u, id=f); rows.append(d)
am = json.loads((STUDY / 'manifests' / 'aitex_manifest.json').read_text())['images']
cov = SM.interior_cover(256, 4096); tiles = SM.grid(256, 4096)
for n, r in sorted(am.items()):
    if r['role'] != 'evaluation_defective': continue
    p = DATA / 'AITEX' / r['path']; assert sha(p.read_bytes()) == r['sha256'], n
    for mm in r['masks']: assert sha((DATA / 'AITEX' / mm['path']).read_bytes()) == mm['sha256'], n
    m = C.decode_aitex([DATA / 'AITEX' / mm['path'] for mm in r['masks']])
    g = np.asarray(Image.open(p).convert('L'))
    d = SM.image_metrics(m, g, cov, tiles); d.update(dataset='aitex', unit='aitex', id=n); rows.append(d)
(HERE / 'rf_aitex_scope_metrics.json').write_text(json.dumps(rows, indent=1))
print('done', len(rows))
