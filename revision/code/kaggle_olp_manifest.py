"""Kaggle CPU session (no GPU, no model): build the canonical front-light manifest of the 21 eligible OLP fabrics.
Fabric by fabric, fetches every front-light PNG listed in the annotations by HTTP range (8 connections) to
/kaggle/tmp/olp_manifest/<fabric>, checks each length against its tar header (olp_fetch), keeps the hashes and deletes
the fabric's images before the next one, so at most one fabric (about 3 GB) is on disk at a time. Writes
/kaggle/working/olp_frontlight_manifest.sha256 (sorted, one line per image) and a per-fabric count file. No image is
scored. Run before the freeze; the manifest then joins the frozen code on the Mac and on Kaggle.
Exits non-zero if any listed image is missing, any hash line is malformed or the total differs from the audit (5,453)."""
import json, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import olp_core as O   # noqa: E402

ANN = HERE / 'olp_annotations'
TMP = Path('/kaggle/tmp/olp_manifest')
OUT = Path('/kaggle/working')
HEX = re.compile(r'^[0-9a-f]{64}$')

lines, counts, t0 = {}, {}, time.time()
for f in O.ELIGIBLE:
    want = {iid for v in O.load_fabric(ANN, f)[0].values() for iid, _, _ in v}
    dest = TMP / f
    r = subprocess.run([sys.executable, '-u', str(HERE / 'olp_fetch.py'), str(dest), '--members', str(HERE / 'olp_members.tsv'),
                        '--annotations', str(ANN), '--threads', '8', '--fabrics', f])
    if r.returncode:
        sys.exit(f'{f}: fetch failed ({r.returncode})')
    got = {}
    for line in (dest / 'FILES.sha256').read_text().splitlines():
        h, p = line.split(None, 1)
        if not HEX.match(h):
            sys.exit(f'{f}: malformed hash line {line!r}')
        got[p] = h
    keys = {f'{f}/{iid}' for iid in want}
    missing = keys - set(got)
    if missing:
        sys.exit(f'{f}: {len(missing)} listed images missing, e.g. {sorted(missing)[:3]}')
    for k in keys:
        lines[k] = got[k]
    counts[f] = len(keys)
    shutil.rmtree(dest)
    print(f'{f}: {len(keys)} images hashed, {time.time() - t0:.0f} s elapsed', flush=True)

if len(lines) != 5453:
    sys.exit(f'{len(lines)} images listed (expected 5453)')
(OUT / 'olp_frontlight_manifest.sha256').write_text(''.join(f'{lines[p]}  {p}\n' for p in sorted(lines)))
(OUT / 'olp_manifest_counts.json').write_text(json.dumps({'counts': counts, 'total': len(lines),
                                                          'seconds': round(time.time() - t0)}, indent=1))
print('manifest written:', len(lines), 'images')
