"""Build a verifiable chronology evidence package from (1) the saved GitHub event snapshot and (2) the private
pre-rewrite backup, without exporting unrelated file contents.

For each protocol document: the blob (its content), the tree objects on the path from the commit root to the blob
(names and hashes of entries only), the commit object, and the chain of commit objects from that commit to the first
descendant commit named in a GitHub push event (as `head` or `before`). Anyone can recompute every SHA-1 from the
raw objects (`git hash-object -t <type> <file>`) and follow the chain to GitHub's server-side event time.
"""
import hashlib, json, subprocess, pathlib

WS = pathlib.Path(__file__).resolve().parents[1]
GIT = WS.parent / 'Final Package/private_backup/github_backup_before_history_rewrite_2026-11-23.git'
OUT = WS / 'audit/chronology_evidence'
EVENTS = WS / 'audit/github_events_snapshot_2026-12-01.json'
DOCS = {  # document -> commit that first contains the frozen text
    'audit_experiments/PROTOCOL_5.md': 'fb0293d', 'audit_experiments/PROTOCOL_5_AMENDMENT_1.md': 'fb0293d',
    'audit_experiments/PROTOCOL_5.sha256': 'fb0293d', 'audit_experiments/PROTOCOL_5_AMENDMENT_1.sha256': 'fb0293d',
    'audit_experiments/PROTOCOL_5_IMPLEMENTATION.md': 'e68e259', 'audit_experiments/PROTOCOL_5_PANEL.txt': '70ac30e',
    'audit_experiments/code/p5_tsfabrics_run.py': '02be1bf',
    'audit_experiments/P5_EXPLORATORY_DINO_INPUT_SIZE.md': '32cbdc3',
    'audit_experiments/P5_EXPLORATORY_DINO_INPUT_SIZE_AMENDMENT_1.md': 'b265428',
    'audit_experiments/P5_EXPLORATORY_E2_BANK_LAYOUT.md': '78d07b8'}


def git(*a, binary=False):
    r = subprocess.run(['git', f'--git-dir={GIT}', *a], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode().strip()


def is_ancestor(a, b):
    return subprocess.run(['git', f'--git-dir={GIT}', 'merge-base', '--is-ancestor', a, b]).returncode == 0


OUT.mkdir(parents=True, exist_ok=True)
objdir = OUT / 'objects'
objdir.mkdir(exist_ok=True)
saved = set()


def save(sha):
    if sha in saved:
        return
    t = git('cat-file', '-t', sha)
    body = git('cat-file', t, sha, binary=True)
    assert hashlib.sha1(f'{t} {len(body)}\0'.encode() + body).hexdigest() == sha, sha
    (objdir / f'{sha}.{t}').write_bytes(body)
    saved.add(sha)


ev = json.loads(EVENTS.read_text())
event_shas = {}
for e in ev:
    if e['type'] == 'PushEvent':
        for k in ('head', 'before'):
            s = e['payload'].get(k)
            if s:
                event_shas.setdefault(s, []).append({'role': k, 'created_at': e['created_at'],
                                                      'ref': e['payload'].get('ref'), 'event_id': e['id']})

order = git('rev-list', '--all', '--reverse', '--topo-order').splitlines()
report = {'how_to_verify': 'For every file objects/<sha>.<type>, `git hash-object -t <type> objects/<sha>.<type>` '
                           'must print <sha>. Follow commit -> tree -> subtree -> blob, then the parent links from the '
                           'document commit to the event commit, whose time GitHub recorded in the event snapshot.',
          'event_snapshot_file': EVENTS.name,
          'event_snapshot_sha256': hashlib.sha256(EVENTS.read_bytes()).hexdigest(),
          'documents': {}}
for path, short in DOCS.items():
    c = git('rev-parse', short)
    save(c)
    cur = git('rev-parse', f'{c}^{{tree}}')
    save(cur)
    for p in path.split('/'):
        line = [l for l in git('cat-file', '-p', cur).splitlines() if l.split('\t')[-1] == p][0]
        cur = line.split()[2]
        save(cur)
    blob = cur
    found = next((s for s in order if s in event_shas and is_ancestor(c, s)), None)
    chain = []
    if found:
        mids = git('rev-list', '--ancestry-path', f'{c}..{found}').splitlines() if found != c else []
        for s in mids:
            save(s)
        chain = [c] + list(reversed(mids))
    report['documents'][path] = {
        'commit': c, 'commit_time_from_git_metadata': git('show', '-s', '--format=%ad', '--date=iso', c),
        'blob': blob, 'blob_sha256': hashlib.sha256(git('cat-file', 'blob', blob, binary=True)).hexdigest(),
        'chain_to_event_commit': chain, 'event_commit': found, 'events': event_shas.get(found, [])}
(OUT / 'evidence_index.json').write_text(json.dumps(report, indent=1))
for p, d in report['documents'].items():
    e = d['events']
    print(p.split('/')[-1][:44].ljust(45), d['commit'][:7], 'sha256', d['blob_sha256'][:12], '| event commit',
          (d['event_commit'] or 'NONE')[:7], 'chain', len(d['chain_to_event_commit']),
          min((x['created_at'] for x in e), default=''))
print(len(saved), 'objects saved')
