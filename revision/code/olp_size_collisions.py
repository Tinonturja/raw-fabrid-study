"""Check OLP PNG members with identical byte size within a fabric: fetch each by HTTP Range, compare SHA-256.
Downloads only the colliding files (a few tens of MB) and keeps hashes only. Output: audit/olp/size_collisions.json"""
import hashlib, http.client, json, ssl
from collections import defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
OLP = WS / 'audit' / 'olp'
HOST, PATH = 'www.lfb.rwth-aachen.de', '/download/olp-dataset.tar'   # as in olp_remote_audit.py


def get(start, length):
    for _ in range(5):
        try:
            c = http.client.HTTPSConnection(HOST, timeout=120, context=ssl.create_default_context())
            c.request('GET', PATH, headers={'Range': f'bytes={start}-{start + length - 1}'})
            r = c.getresponse(); b = r.read(); c.close()
            if r.status == 206 and len(b) == length:
                return b
        except Exception:
            pass
    raise IOError(f'range {start}+{length} failed')


rows = [l.split('\t') for l in (OLP / 'members.tsv').read_text().splitlines()]
groups = defaultdict(list)
for off, size, typ, name, *_ in rows:
    if name.endswith('.png'):
        groups[(name.split('/')[0], int(size))].append((int(off) + 512, name))   # data follows the 512-byte header
out = []
for (fab, size), mem in sorted(groups.items()):
    if len(mem) < 2:
        continue
    hs = {name: hashlib.sha256(get(off, size)).hexdigest() for off, name in mem}
    out.append({'fabric': fab, 'bytes': size, 'files': hs, 'identical': len(set(hs.values())) < len(hs)})
    print(fab, size, 'IDENTICAL' if out[-1]['identical'] else 'different', list(hs))
(OLP / 'size_collisions.json').write_text(json.dumps(out, indent=1))
print(sum(o['identical'] for o in out), 'of', len(out), 'size collisions are byte-identical files')
