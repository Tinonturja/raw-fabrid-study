"""Fetch OLP front-light images from the remote tar by HTTP range (no full download).

Usage: python code/olp_fetch.py DEST [--fabrics Textile_8 ...] [--scans 2 ...] [--normal-only] [--per-scan N]
Writes DEST/<fabric>/dataset.json (copied from the audit) and DEST/<fabric>/<scan>/<x>_flNNNN.png, checks each file's
length against the tar header, and appends `sha256  relative/path` to DEST/FILES.sha256. Resumable: a file already
listed in FILES.sha256 with a matching hash is skipped. Back-light files are never fetched.
"""
import argparse, hashlib, http.client, shutil, ssl, sys, time
from pathlib import Path

HOST, PATH = 'www.lfb.rwth-aachen.de', '/download/olp-dataset.tar'
WS = Path(__file__).resolve().parents[1]
AUDIT = WS / 'audit' / 'olp'


def get(start, length, tries=6):
    for k in range(tries):
        try:
            c = http.client.HTTPSConnection(HOST, timeout=300, context=ssl.create_default_context())
            c.request('GET', PATH, headers={'Range': f'bytes={start}-{start + length - 1}'})
            r = c.getresponse(); b = r.read(); c.close()
            if r.status == 206 and len(b) == length:
                return b
            raise IOError(f'status {r.status}, {len(b)} of {length} bytes')
        except Exception as e:
            print('retry', k + 1, e, flush=True); time.sleep(5 * (k + 1))
    sys.exit(f'range {start}+{length} failed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dest')
    ap.add_argument('--fabrics', nargs='*')
    ap.add_argument('--scans', nargs='*')
    ap.add_argument('--normal-only', action='store_true')
    ap.add_argument('--per-scan', type=int, default=0)
    ap.add_argument('--members', default=str(AUDIT / 'members.tsv'))
    ap.add_argument('--annotations', default=str(AUDIT / 'files'), help='folder with <fabric>/dataset.json')
    ap.add_argument('--threads', type=int, default=1, help='parallel range requests')
    a = ap.parse_args()
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    if a.fabrics is None:
        sys.path.insert(0, str(Path(__file__).parent))
        import olp_core as O
        a.fabrics = list(O.ELIGIBLE)
    man = dest / 'FILES.sha256'
    have = {}
    if man.exists():
        for line in man.read_text().splitlines():
            h, p = line.split(None, 1)
            have[p] = h
    rows = [l.rstrip('\n').split('\t') for l in Path(a.members).read_text().splitlines()]
    want = []
    for f in a.fabrics:
        (dest / f).mkdir(exist_ok=True)
        shutil.copyfile(Path(a.annotations) / f / 'dataset.json', dest / f / 'dataset.json')
        sel = [r for r in rows if r[3].startswith(f + '/') and '_fl' in r[3].rsplit('/', 1)[-1] and r[3].endswith('.png')]
        if a.scans:
            sel = [r for r in sel if r[3].split('/')[1] in a.scans]
        if a.normal_only:
            sel = [r for r in sel if r[3].rsplit('/', 1)[-1].startswith('c_')]
        if a.per_scan:
            by = {}
            for r in sorted(sel, key=lambda r: r[3]):
                by.setdefault(r[3].split('/')[1], []).append(r)
            sel = [r for v in by.values() for r in v[:a.per_scan]]
        want += sel
    todo = [r for r in want if not (r[3] in have and (dest / r[3]).exists()
                                    and hashlib.sha256((dest / r[3]).read_bytes()).hexdigest() == have[r[3]])]

    def one(r):
        b = get(int(r[0]) + 512, int(r[1]))
        out = dest / r[3]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b)
        return r[3], hashlib.sha256(b).hexdigest(), len(b)

    t0, nbytes = time.time(), 0
    from concurrent.futures import ThreadPoolExecutor
    with open(man, 'a') as mf, ThreadPoolExecutor(max(1, a.threads)) as ex:
        for j, (name, h, n) in enumerate(ex.map(one, todo)):
            mf.write(f'{h}  {name}\n'); mf.flush()
            nbytes += n
            if (j + 1) % 20 == 0:
                dt = time.time() - t0
                print(f'{j + 1}/{len(todo)} files {nbytes / 1e9:.2f} GB {nbytes / dt / 1e6:.2f} MB/s', flush=True)
    dt = time.time() - t0
    print(f'done: {len(want)} files listed, {len(todo)} fetched, {nbytes / 1e9:.3f} GB in {dt:.0f}s '
          f'({nbytes / max(dt, 1e-9) / 1e6:.2f} MB/s)')


if __name__ == '__main__':
    main()
