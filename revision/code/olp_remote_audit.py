"""OLP feasibility audit without downloading the 60 GB archive.

Walks the tar headers of https://www.lfb.rwth-aachen.de/download/olp-dataset.tar with HTTP range requests (512 bytes
per member, skipping file data), records every member's name and size, and downloads only small text members
(LICENSE, README, *.json, *.txt, *.md, *.csv under 50 MB). Image pixels are never downloaded, except the PNG/JPEG
header bytes of a sample of images to read their pixel size. Output: audit/olp/ (members.tsv, the small files, summary).
Resumable: members.tsv is appended as it goes; rerun continues from the last offset.
"""
import http.client, json, os, pathlib, ssl, struct, sys, time

HOST, PATH = 'www.lfb.rwth-aachen.de', '/download/olp-dataset.tar'
OUT = pathlib.Path(__file__).resolve().parents[1] / 'audit' / 'olp'
OUT.mkdir(parents=True, exist_ok=True)
SMALL = ('.json', '.txt', '.md', '.csv', '.yaml', '.yml')
conn = None


def get(start, length, tries=5):
    global conn
    for k in range(tries):
        try:
            if conn is None:
                conn = http.client.HTTPSConnection(HOST, timeout=60, context=ssl.create_default_context())
            conn.request('GET', PATH, headers={'Range': f'bytes={start}-{start + length - 1}'})
            r = conn.getresponse()
            b = r.read()
            if r.status != 206 or len(b) != length:
                raise IOError(f'status {r.status}, {len(b)} bytes')
            return b
        except Exception as e:
            conn = None
            time.sleep(2 * (k + 1))
            if k == tries - 1:
                raise


def parse(h):
    name = h[0:100].rstrip(b'\0').decode('utf-8', 'replace')
    prefix = h[345:500].rstrip(b'\0').decode('utf-8', 'replace')
    size_f = h[124:136]
    size = int.from_bytes(size_f[1:], 'big') if size_f[0] & 0x80 else int(size_f.rstrip(b'\0 ').decode() or '0', 8)
    typ = h[156:157].decode() or '0'
    return (prefix + '/' + name) if prefix else name, size, typ


def png_size(b):
    if b[:8] == b'\x89PNG\r\n\x1a\n':
        return struct.unpack('>II', b[16:24])
    return None


tsv = OUT / 'members.tsv'
off = 0
if tsv.exists():
    last = tsv.read_text().strip().splitlines()
    if last:
        o, s = last[-1].split('\t')[:2]
        off = int(o) + 512 + ((int(s) + 511) // 512) * 512
f = open(tsv, 'a')
longname = None
n = 0
TOTAL = 60071526400
while off < TOTAL:
    h = get(off, 512)
    if h == b'\0' * 512:
        break
    name, size, typ = parse(h)
    if typ == 'L':                                  # GNU long name: data block holds the real name
        longname = get(off + 512, size).rstrip(b'\0').decode('utf-8', 'replace')
        off += 512 + ((size + 511) // 512) * 512
        continue
    if typ == 'x':                                  # pax header: may carry path
        data = get(off + 512, size).decode('utf-8', 'replace')
        for line in data.splitlines():
            if ' path=' in line:
                longname = line.split(' path=', 1)[1]
        off += 512 + ((size + 511) // 512) * 512
        continue
    if longname:
        name, longname = longname, None
    extra = ''
    if typ == '0' and (name.lower().endswith(SMALL) or os.path.basename(name).upper().startswith(('LICENSE', 'README'))) \
            and size < 50_000_000:
        dest = OUT / 'files' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != size:
            dest.write_bytes(get(off + 512, size) if size else b'')
        extra = 'saved'
    elif typ == '0' and name.lower().endswith('.png') and n % 50 == 0:
        ps = png_size(get(off + 512, 32))
        extra = f'png {ps[0]}x{ps[1]}' if ps else 'png ?'
    f.write(f'{off}\t{size}\t{typ}\t{name}\t{extra}\n')
    f.flush()
    n += 1
    if n % 500 == 0:
        print(time.strftime('%H:%M:%S'), n, 'members', f'{off / TOTAL:.1%}', flush=True)
    off += 512 + ((size + 511) // 512) * 512
print('DONE', n, 'members', flush=True)
(OUT / 'walk_complete.txt').write_text(f'{n} members, ended at offset {off}\n')
