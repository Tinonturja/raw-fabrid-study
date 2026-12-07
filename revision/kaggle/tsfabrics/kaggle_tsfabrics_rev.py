"""Revision R on TSFabrics (Kaggle GPU). Three parts, each resumable at cluster boundaries:

  A  identity: re-derive the Protocol 5 test subsets with the frozen selection code and compare image IDs, labels,
     sizes and defect-pixel counts with the historical records (tsfabrics_historical_records.json); write SHA-256 of
     every frame and mask used now (test frames and all bank reference frames). No detector is run.
     Historical input hashes do not exist and are NOT recovered by this step; it shows only whether the current
     files reproduce the historical selection and records.
  B  E2 extension (Q2): paired tile/full-frame banks x R2/R1, DINOv2 and WRN-50, seeds 13017/13027/13037, for
     two bank regimes: leave-cluster-out (as Protocol 5) and leave-condition-group-out (bank only from other
     condition groups of the same texture). The second differs from the first only for G1 (C1, C4, C5) and
     G4 (C6, C7); for C2 (G2) and C9 (G6) the cluster is the whole group, so the regimes coincide and B is run once.
  C  Q1 bank refits: five fresh WRN-50 PatchCore-style banks per cluster (reference tiles, positions and coreset
     redrawn; Protocol 5 leave-cluster-out regime), R1 and R2.

Usage on Kaggle (paths are the notebook's; see protocol/KAGGLE_TSFABRICS.md):
  python kaggle_tsfabrics_rev.py A --records tsfabrics_historical_records.json
  python kaggle_tsfabrics_rev.py B [--limit 2]
  python kaggle_tsfabrics_rev.py C [--limit 2]
Requires p5_core.py, p5_models.py, p5_e2_bank_layout.py, p5_tsfabrics_run.py, p5_run.py (repository commit 4688a36)
and rev_core.py, rev_run.py next to this file.
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_core as C                 # noqa: E402
import p5_models as M               # noqa: E402
import p5_tsfabrics_run as T        # noqa: E402  (frozen Protocol 5 TSFabrics indexing and selection)
import rev_core as R                # noqa: E402

GROUP = {'C1': 'G1', 'C4': 'G1', 'C5': 'G1', 'C2': 'G2', 'C3': 'G3', 'C6': 'G4', 'C7': 'G4',
         'C8': 'G5', 'C9': 'G6', 'C10': 'G7', 'C11': 'G8'}       # frozen pilot condition table
OUT = Path(os.environ.get('REV_TSF_OUT', '/kaggle/working/revision_tsfabrics'))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def by_cluster():
    d = {}
    for s, (t, c) in T.CLUSTERS.items():
        d.setdefault(c, []).append(s)
    return d


def p5_subsets(idx):
    """Exactly the Protocol 5 test selection: one RNG stream (seed 13017) over the 7 test clusters in order."""
    rng = np.random.default_rng(M.SEED)
    bc = by_cluster()
    out = {}
    for c in T.TEST:
        items = []
        for s in bc[c]:
            labels, imgs, masks = idx[s]
            dfr = sorted(i for i in masks.get('defect', {}) if i in imgs)
            nfr = sorted(i for i, lab in labels.items() if lab == 1 and i in imgs and i not in masks.get('defect', {}))
            cfr = sorted(i for i, lab in labels.items() if lab == 2 and i in imgs and i not in masks.get('defect', {}))
            items += [(s, i, 'defect') for i in dfr] + [(s, i, 'normal') for i in nfr] + [(s, i, 'cutline') for i in cfr]
        d = [x for x in items if x[2] == 'defect']
        n = [x for x in items if x[2] == 'normal']
        cu = [x for x in items if x[2] == 'cutline']
        d = [d[k] for k in sorted(rng.choice(len(d), min(len(d), T.CAP_DEFECT), replace=False))]
        n = [n[k] for k in sorted(rng.choice(len(n), min(len(n), len(d)), replace=False))]
        cu = [cu[k] for k in sorted(rng.choice(len(cu), min(len(cu), T.CAP_CUT), replace=False))] if cu else []
        out[c] = d + n + cu
    return out


def ref_frames(idx, c, regime):
    """Label-1 frames available for the bank of test cluster c. 'cluster': other clusters of the same texture
    (Protocol 5). 'group': other condition groups of the same texture."""
    tex = T.CLUSTERS[by_cluster()[c][0]][0]
    keep = (lambda cc: cc != c) if regime == 'cluster' else (lambda cc: GROUP[cc] != GROUP[c])
    return [(s, i) for s, (t, cc) in T.CLUSTERS.items() if t == tex and keep(cc)
            for i, lab in sorted(idx[s][0].items()) if lab == 1 and i in idx[s][1]]


# ---------------- gates for scoring parts ----------------

def require_frozen_protocol():
    here = Path(__file__).resolve().parent
    proto, want = here / 'REVISION_PROTOCOL.md', here / 'REVISION_PROTOCOL.sha256'
    if not (proto.exists() and want.exists() and fsha(proto) == want.read_text().split()[0]):
        sys.exit('parts B and C need the frozen REVISION_PROTOCOL.md with a matching REVISION_PROTOCOL.sha256')


def require_identity():
    """Part A must have passed: identical IDs and records for all 7 clusters, and a hash manifest of every file."""
    p = OUT / 'A_identity.json'
    if not p.exists():
        sys.exit('run part A first')
    rep = json.loads(p.read_text())
    bad = [c for c, v in rep['clusters'].items() if not v['same_ids'] or v['n_mismatching_records']]
    if bad or set(rep['clusters']) != set(T.TEST):
        sys.exit(f'part A did not pass for {bad or "missing clusters"}; scoring is not allowed')
    return rep['current_sha256']


MANIFEST = {}


def checked(path):
    key = str(path).split('/input/')[-1]
    want = MANIFEST.get(key)
    if want is None or fsha(path) != want:
        sys.exit(f'{key}: not in the part A manifest or hash differs')
    return path


def rgb_checked(path):
    return T.rgb(checked(path))


def mask_checked(paths, shape):
    return T.gray_mask([checked(p) for p in paths], shape)


# ---------------- A: identity ----------------

def part_a(root, idx, records):
    hist = json.loads(Path(records).read_text())
    sub = p5_subsets(idx)
    rep = {'note': 'Historical TSFabrics input hashes were never recorded; this report compares IDs, labels, sizes '
                   'and defect-pixel counts with the historical per-image records and hashes the current files.',
           'clusters': {}, 'current_sha256': {}}
    for c in T.TEST:
        cur = {f'{s}/{i}': (s, i, kind) for s, i, kind in sub[c]}
        old = {r['id']: r for r in hist[c]}
        same_ids = set(cur) == set(old)
        mism = []
        for k, (s, i, kind) in cur.items():
            p = idx[s][1][i]
            with Image.open(p) as im:
                w, h = im.size
            rep['current_sha256'][p.split('/input/')[-1]] = fsha(p)
            dpx = 0
            if kind == 'defect':
                for mp in idx[s][2]['defect'][i]:
                    rep['current_sha256'][mp.split('/input/')[-1]] = fsha(mp)
                dpx = int(T.gray_mask(idx[s][2]['defect'][i], (640, 800)).sum())
            o = old.get(k)
            if o is None or o['defect'] != (kind == 'defect') or [o['h'], o['w']] != [h, w] or o['defect_px'] != dpx:
                mism.append({'id': k, 'now': [kind, h, w, dpx], 'then': None if o is None else
                             [o['defect'], o['h'], o['w'], o['defect_px']]})
        for regime in ('cluster', 'group'):
            for s, i in ref_frames(idx, c, regime):
                p = idx[s][1][i]
                key = p.split('/input/')[-1]
                if key not in rep['current_sha256']:
                    rep['current_sha256'][key] = fsha(p)
        rep['clusters'][c] = {'n_now': len(cur), 'n_then': len(old), 'same_ids': same_ids,
                              'n_mismatching_records': len(mism), 'mismatches': mism[:50]}
        log(c, 'ids equal' if same_ids else 'IDS DIFFER', len(mism), 'record mismatches')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'A_identity.json').write_text(json.dumps(rep, indent=1))
    log('A done:', sum(v['same_ids'] for v in rep['clusters'].values()), 'of 7 clusters reproduce the historical IDs')
    failed = [c for c, v in rep['clusters'].items() if not v['same_ids'] or v['n_mismatching_records']]
    if failed or set(rep['clusters']) != set(T.TEST):
        log('A FAILED for', failed or 'missing clusters', '(report written; parts B and C will refuse)')
        sys.exit(3)


# ---------------- B: E2 extension ----------------

class TsfE2:
    """E2 adapter. Sources: up to 80 label-1 reference frames drawn with seed 13018 from the regime's pool;
    candidate windows: the 12 edge-aligned 256-pixel grid tiles of each source frame."""

    def __init__(self, idx, c, regime):
        self.idx, self.c, self.regime = idx, c, regime

    def bank_sources(self, *_):
        import p5_e2_bank_layout as E
        ref = ref_frames(self.idx, self.c, self.regime)
        pick = np.sort(np.random.default_rng(13018).choice(len(ref), min(E.N_SRC, len(ref)), replace=False))
        sources, cands = [], []
        for si, k in enumerate(pick):
            s, i = ref[k]
            p = self.idx[s][1][i]
            sources.append((f'{s}/{i}', lambda p=p: rgb_checked(p)))
            cands += [(si, y, x, None) for y, x in C.grid_layout(640, 800, 256)]
        return sources, cands

    def check_tile(self, *a):
        return


def test_items(idx, sel, limit):
    if limit:
        d = [x for x in sel if x[2] == 'defect'][:limit]
        sel = d + [x for x in sel if x[2] != 'defect'][:limit]
    for s, i, kind in sel:
        im = rgb_checked(idx[s][1][i])
        m = mask_checked(idx[s][2]['defect'][i], (640, 800)) if kind == 'defect' else np.zeros((640, 800), bool)
        yield f'{s}/{i}', kind, im, m


@torch.inference_mode()
def part_b(idx, limit, dev):
    import p5_e2_bank_layout as E
    import rev_run as S
    fams = {k: S.make_fam(v, dev) for k, v in E.FAMS.items()}
    prov = S.provenance(dev)
    sub = p5_subsets(idx)
    od = OUT / ('B_smoke' if limit else 'B_full'); od.mkdir(parents=True, exist_ok=True)
    for c in T.TEST:
        regimes = ['cluster', 'group'] if GROUP[c] in ('G1', 'G4') else ['cluster']
        for regime in regimes:
            path = od / f'{c}__{regime}.npz'
            expect = {'question': 'Q2', 'dataset': 'tsfabrics', 'unit': c, 'family': 'D+W', 'regime': regime,
                      'seeds': list(E.SEEDS), 'arms': list(E.ARMS)}
            if S.unit_done(path, expect, prov):
                log(c, regime, 'done earlier'); continue
            t0 = time.time()
            ad = TsfE2(idx, c, regime)
            sources, cands = ad.bank_sources()
            scs, binfo = {}, {}
            for fk, fam in fams.items():
                banks, info = E.build_banks(fam, ad, sources, cands)
                binfo[fk] = info
                scs[fk] = {(kind, s): E.scorer(fam, b, dev) for (kind, s), b in banks.items()}
            hists, recs = [], []
            for k, kind, im, mask in test_items(idx, sub[c], limit):
                hh = {}
                for fk, fam in fams.items():
                    for lay in E.LAYOUTS:
                        flds, _ = E.fields(fam, scs[fk], im, lay, dev)
                        for (bk, s), fld in flds.items():
                            hh[E.arm(fk, bk, lay, s)] = C.hist(C.to_bins(fld), mask)
                hists.append(hh)
                recs.append({'id': k, 'kind': kind, 'defect_px': int(mask.sum())})
            S.save_unit(path, hists, E.ARMS, {'part': 'B', 'question': 'Q2', 'dataset': 'tsfabrics', 'unit': c,
                                              'cluster': c, 'regime': regime, 'stage': od.name, 'expected': expect,
                                              'banks': binfo,
                                              'bank_groups': sorted({GROUP[T.CLUSTERS[k.split('/')[0]][1]] for k, _ in sources}),
                                              'images': recs, 'seconds': time.time() - t0, 'provenance': prov})
            log(c, regime, 'done', f'{time.time() - t0:.0f}s')


# ---------------- C: five fresh WRN-50 bank fits ----------------

@torch.inference_mode()
def part_c(idx, limit, dev):
    import rev_run as S
    fam = M.WRN(dev)
    prov = S.provenance(dev)
    sub = p5_subsets(idx)
    od = OUT / ('C_smoke' if limit else 'C_full'); od.mkdir(parents=True, exist_ok=True)
    grid = C.grid_layout(640, 800)
    for c in T.TEST:
        path = od / f'{c}.npz'
        expect = {'question': 'Q1', 'dataset': 'tsfabrics', 'unit': c, 'family': 'wrn50',
                  'seeds': list(R.BASE_SEEDS), 'arms': R.q1_arms()}
        if S.unit_done(path, expect, prov):
            log(c, 'done earlier'); continue
        t0 = time.time()
        ref = ref_frames(idx, c, 'cluster')
        scs, binfo = {}, {}
        for fi, base in enumerate(R.BASE_SEEDS):
            rng, seeds = R.streams(base, f'q1|tsfabrics|{c}')
            pick = np.sort(rng['select'].choice(len(ref), min(len(ref), 1000), replace=False))
            windows = []
            for k in pick:
                s, i = ref[k]
                y, x = grid[int(rng['select'].integers(len(grid)))]
                windows.append((idx[s][1][i], y, x, 256, 256))
            n, per = R.candidate_plan(len(windows), R.wrn_positions(256, 256))
            X, rec = S.sample_windows(fam, rgb_checked, windows, per, rng['sample'])
            bank = S.coreset(X, R.BANK_SIZE, seeds['coreset'])
            mu, prec = M.SharedGauss.fit(X)
            scs[f'f{fi}'] = {'patchcore': M.PatchCore(bank, dev), 'gauss': M.SharedGauss(mu, prec, len(X), dev)}
            binfo[f'f{fi}'] = {'base_seed': base, 'stream_states': seeds, 'per_window': per,
                               'candidates': int(len(X)), 'bank_sha256': M.digest(bank),
                               'sources': [[w[0].split('/input/')[-1], w[1], w[2]] for w in windows]}
            del X
        arms = R.q1_arms()
        hists, recs = [], []
        for k, kind, im, mask in test_items(idx, sub[c], limit):
            hh = {}
            for lay, geo in (('R1', (None, None)), ('R2', (256, 256))):
                for (bk, sn), fld in S.layout_fields(fam, scs, im, *geo).items():
                    hh[f'{sn}|{lay}|{bk}'] = C.hist(C.to_bins(fld), mask)
            hists.append(hh)
            recs.append({'id': k, 'kind': kind, 'defect_px': int(mask.sum())})
        S.save_unit(path, hists, arms, {'part': 'C', 'question': 'Q1', 'dataset': 'tsfabrics', 'unit': c,
                                        'cluster': c, 'stage': od.name, 'expected': expect, 'banks': binfo,
                                        'images': recs, 'seconds': time.time() - t0, 'provenance': prov})
        log(c, 'done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=('A', 'B', 'C'))
    ap.add_argument('--records')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--root', help='dataset root (default: search /kaggle/input)')
    a = ap.parse_args()
    root = Path(a.root) if a.root else T.find_root()
    torch.manual_seed(M.SEED)
    dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    idx = {s: T.index_scenario(root, s) for s in T.CLUSTERS}
    if a.part == 'A':
        part_a(root, idx, a.records)
    else:
        require_frozen_protocol()          # also for --limit: no test image is scored before the freeze
        MANIFEST.update(require_identity())
        (part_b if a.part == 'B' else part_c)(idx, a.limit, dev)
