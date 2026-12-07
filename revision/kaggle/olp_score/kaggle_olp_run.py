"""Kaggle GPU session: OLP scoring for the fabrics that protocol section 10.7 assigns to Kaggle (after the freeze).

Usage (from the package folder): python kaggle_olp_run.py --banks DIR [--fabrics Textile_6 ...] [--resume DIR]
- --banks DIR: the Mac-built banks of these fabrics (olp_run.py --build-banks; files <fabric>__<scan>.pt and
  BANKS.sha256), copied to Kaggle's local disk first. Protocol 10.7: Kaggle never builds an OLP bank.
- Refuses unless REVISION_PROTOCOL.md and REVISION_PROTOCOL.sha256 sit next to the code and match (olp_run checks).
- Fabrics default to every fabric assigned to Kaggle in olp_assignment.json; a fabric not assigned to Kaggle is refused.
- --resume DIR: a previous session's results/olp folder (added as an input); copied first, so completed units are
  validated and skipped (olp_run / rev_run resume rules).
- Images are fetched to /kaggle/tmp/olp_data (8 connections) and checked against olp_frontlight_manifest.sha256.
- Outputs: /kaggle/working/results/olp/full/. Download them to the Mac's results/olp/full/ (and back them up).
Exits non-zero on any failure."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path('/kaggle/working/results/olp')
DATA = Path('/kaggle/tmp/olp_data')

ap = argparse.ArgumentParser()
ap.add_argument('--fabrics', nargs='*')
ap.add_argument('--resume')
ap.add_argument('--banks', required=True)
a = ap.parse_args()
asg = json.loads((HERE / 'olp_assignment.json').read_text())['assignment']
kag = sorted(f for f, q in asg.items() if q == 'kaggle')
fabrics = a.fabrics or kag
bad = [f for f in fabrics if f not in kag]
if bad:
    sys.exit(f'not assigned to Kaggle: {bad}')
if a.resume:
    shutil.copytree(a.resume, OUT, dirs_exist_ok=True)
for f in fabrics:
    r = subprocess.run([sys.executable, '-u', str(HERE / 'olp_fetch.py'), str(DATA), '--fabrics', f, '--threads', '8',
                        '--members', str(HERE / 'olp_members.tsv'), '--annotations', str(HERE / 'olp_annotations')])
    if r.returncode:
        sys.exit(f'fetch failed for {f}')
    r = subprocess.run([sys.executable, '-u', str(HERE / 'olp_run.py'), '--root', str(DATA), '--fabrics', f,
                        '--manifest', str(HERE / 'olp_frontlight_manifest.sha256'), '--out', str(OUT),
                        '--banks', a.banks])
    if r.returncode:
        sys.exit(f'olp_run failed for {f} ({r.returncode})')
    for p in (DATA / f).rglob('*_fl*.png'):
        p.unlink()                                    # session scratch only; outputs keep every image hash
print('KAGGLE OLP FABRICS DONE:', fabrics)
