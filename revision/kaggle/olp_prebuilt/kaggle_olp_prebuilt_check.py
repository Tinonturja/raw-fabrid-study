"""Kaggle training-only check of protocol 10.7 (revised): score the Mac's timing fold with banks built on the Mac.

No test image, mask or annotation geometry is read; nothing is scored for AP. Run from the package folder (notebook
cell). Steps: fetch the same 15 defect-free front-light images of Textile_8 scan 2 that the Mac used (hashes must
equal the Mac's), then `olp_run.py --timing --dump --banks banks` (banks built by the Mac with
`olp_run.py --timing --build-banks`; every file is checked against banks/BANKS.sha256). Writes
/kaggle/working/olp_prebuilt/timing/. Exits non-zero on any failure."""
import json, platform, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path('/kaggle/working/olp_prebuilt')
DATA = Path('/kaggle/tmp/olp_data')
PY = sys.executable

OUT.mkdir(parents=True, exist_ok=True)
if DATA.exists():
    shutil.rmtree(DATA)
r = subprocess.run([PY, '-u', str(HERE / 'olp_fetch.py'), str(DATA), '--members', str(HERE / 'olp_members_subset.tsv'),
                    '--annotations', str(HERE / 'olp_annotations'), '--fabrics', 'Textile_8', '--scans', '2',
                    '--normal-only', '--per-scan', '15'])
if r.returncode:
    sys.exit(f'fetch failed ({r.returncode})')
mac = dict(reversed(l.split(None, 1)) for l in (HERE / 'mac_files.sha256').read_text().splitlines())
got = dict(reversed(l.split(None, 1)) for l in (DATA / 'FILES.sha256').read_text().splitlines())
if not (len(mac) == 15 and all(got.get(p) == h for p, h in mac.items())):
    sys.exit('image hashes differ from the Mac')
print('same 15 images as the Mac', flush=True)
t0 = time.time()
r = subprocess.run([PY, '-u', str(HERE / 'olp_run.py'), '--root', str(DATA), '--fabrics', 'Textile_8', '--timing',
                    '--dump', '--banks', str(HERE / 'banks'), '--out', str(OUT)])
if r.returncode:
    sys.exit(f'olp_run failed ({r.returncode})')
m = json.loads((OUT / 'timing' / 'Textile_8__1.json').read_text())
summary = {'wall_s': time.time() - t0, 'unit_seconds': m['seconds'], 'accelerator': m['accelerator'],
           'python': platform.python_version(),
           'banks': {k: {'bank_sha256': v['bank_sha256'], 'prebuilt': v.get('prebuilt'), 'load_s': v.get('load_s')}
                     for k, v in m['banks'].items()}}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
print('PREBUILT CHECK DONE', json.dumps(summary, indent=1), flush=True)
