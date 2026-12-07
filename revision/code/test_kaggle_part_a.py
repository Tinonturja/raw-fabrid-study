"""Synthetic end-to-end test of the Kaggle TSFabrics script on a fake dataset tree (no real images).
Checks: part A runs and reports mismatches against the historical records (the fake data cannot match them);
parts B and C refuse to run without the frozen protocol and without a passing part A."""
import csv, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / 'kaggle_package_tsfabrics'
sys.path.insert(0, str(PKG))
import p5_tsfabrics_run as T  # noqa: E402

root = Path(tempfile.mkdtemp()) / 'TSF'
rng = np.random.default_rng(0)
for s, (t, c) in T.CLUSTERS.items():
    (root / 'IMAGE' / s).mkdir(parents=True)
    (root / 'CSV').mkdir(exist_ok=True)
    rows = []
    for i in range(1, 9):
        lab = 1 if i <= 5 else (2 if i == 6 else 4)
        if c not in T.TEST and lab == 4:
            lab = 1
        Image.fromarray(rng.integers(0, 255, (640, 800), dtype=np.uint8)).save(root / 'IMAGE' / s / f'{i:06d}.jpeg')
        rows.append({'FileName': f'{i:06d}.png', 'Label': lab})
        if lab == 4:
            d = root / 'ANNOTATION' / s / 'defect'; d.mkdir(parents=True, exist_ok=True)
            m = np.zeros((640, 800), np.uint8); m[100:120, 200:230] = 255
            Image.fromarray(m).save(d / f'{i:06d}.png')
    with open(root / 'CSV' / f'{s}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['FileName', 'Label']); w.writeheader(); w.writerows(rows)
out = root.parent / 'out'
env = dict(os.environ, REV_TSF_OUT=str(out))
script = str(PKG / 'kaggle_tsfabrics_rev.py')
fails = []


def run(*args):
    return subprocess.run([sys.executable, script, *args, '--root', str(root)], capture_output=True, text=True, env=env)


r = run('B')
ok = r.returncode != 0 and 'frozen REVISION_PROTOCOL' in (r.stdout + r.stderr)
print(('PASS' if ok else 'FAIL'), 'part B refuses without a frozen protocol'); fails += [] if ok else ['B1']
r = run('A', '--records', str(PKG / 'tsfabrics_historical_records.json'))
rep = json.loads((out / 'A_identity.json').read_text()) if (out / 'A_identity.json').exists() else None
ok = r.returncode == 3 and rep is not None and all(not v['same_ids'] for v in rep['clusters'].values()) \
    and len(rep['current_sha256']) > 0
print(('PASS' if ok else 'FAIL'), 'part A reports mismatching IDs on fake data, writes the report and exits with status 3',
      '' if ok else r.stderr[-800:]); fails += [] if ok else ['A']
# with a protocol + digest present, scoring must still refuse because part A did not pass
(PKG / 'REVISION_PROTOCOL.md').write_text('test'); import hashlib
(PKG / 'REVISION_PROTOCOL.sha256').write_text(hashlib.sha256(b'test').hexdigest())
try:
    r = run('C')
    ok = r.returncode != 0 and 'part A did not pass' in (r.stdout + r.stderr)
    print(('PASS' if ok else 'FAIL'), 'part C refuses when part A failed'); fails += [] if ok else ['C']
finally:
    (PKG / 'REVISION_PROTOCOL.md').unlink(); (PKG / 'REVISION_PROTOCOL.sha256').unlink()
print('all passed' if not fails else f'{len(fails)} failed')
sys.exit(1 if fails else 0)
