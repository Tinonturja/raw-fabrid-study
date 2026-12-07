"""Revision R runner (Q1 bank refits, Q2 E2 on AITEX, Q3 coreset-vs-random paired banks, Q4 window size).
Protocol: protocol/REVISION_PROTOCOL.md (hash-checked before any non-timing run).

Usage (from the revision folder, with the study environment):
  python code/rev_run.py q1 --dataset rawfabrid|aitex [--units Rollo1A ...] [--limit 2] [--timing]
  python code/rev_run.py q2 [--limit 2] [--timing]                       (AITEX)
  python code/rev_run.py q3 [--units ...] [--limit 2] [--timing]         (RAW-FABRID, DINOv2)
  python code/rev_run.py q4 --dataset rawfabrid|aitex [--families wrn dino] [--units ...] [--limit 2] [--timing]
--timing: training-only feasibility. Builds the banks of one unit and times feature extraction and scoring on
          three NORMAL TRAINING frames used as stand-ins; no test image, mask or label is read.
--limit:  smoke test on `limit` defective + `limit` clean test images, written to smoke/ (never analysed).
"""
import argparse, hashlib, io, json, math, platform, resource, sys, time, zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WS = Path(__file__).resolve().parents[1]
ROOT = WS.parent
STUDY = ROOT / 'Final Package' / 'repository' / 'study'
DATA = ROOT / 'Final Package' / 'datasets'
sys.path.insert(0, str(STUDY / 'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_core as C          # noqa: E402  (frozen Protocol 5 code, imported read-only)
import p5_models as M        # noqa: E402
import rev_core as R         # noqa: E402

PROTOCOL = WS / 'protocol' / 'REVISION_PROTOCOL.md'
if not PROTOCOL.exists() and (Path(__file__).resolve().parent / 'REVISION_PROTOCOL.md').exists():
    PROTOCOL = Path(__file__).resolve().parent / 'REVISION_PROTOCOL.md'   # Kaggle: protocol sits next to the code
OUT = WS / 'results'
Image.MAX_IMAGE_PIXELS = None


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def device():
    return 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'


def peak_rss_bytes():
    """Peak resident set size of this process as reported by the OS (getrusage). Not accelerator memory."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == 'darwin' else r * 1024)   # macOS reports bytes, Linux kilobytes


def code_hashes():
    """SHA-256 of every code file a run executes or records (revision, Kaggle and frozen Protocol 5 files)."""
    here = Path(__file__).resolve().parent
    code = {p.name: fsha(p) for p in sorted(here.glob('rev_*.py'))}
    for p in sorted(here.glob('kaggle_*.py')):
        code[p.name] = fsha(p)
    for n in ('p5_core.py', 'p5_models.py', 'p5_e2_bank_layout.py', 'p5_tsfabrics_run.py', 'p5_run.py'):
        q = STUDY / 'code' / n
        q = q if q.exists() else here / n      # Kaggle: frozen files sit next to this one
        code[n] = fsha(q) if q.exists() else None
    return code


CODE_AT_START = code_hashes()   # taken at import, i.e. the code this process actually executes


def code_changed_since_start():
    now = code_hashes()
    return sorted(k for k in set(now) | set(CODE_AT_START) if now.get(k) != CODE_AT_START.get(k))


def provenance(dev):
    code = dict(CODE_AT_START)
    hub = Path(torch.hub.get_dir())
    w = {p.name: fsha(p) for p in sorted((hub / 'checkpoints').glob('*.pth'))}
    hub_dirs = sorted(hub.glob('facebookresearch_dinov2_7764ea0f*'))
    dino_src = None
    if hub_dirs:
        hh = hashlib.sha256()
        for p in sorted(q for q in hub_dirs[0].rglob('*.py') if '__pycache__' not in q.parts):
            hh.update(p.relative_to(hub_dirs[0]).as_posix().encode()); hh.update(p.read_bytes())
        dino_src = hh.hexdigest()
    return {'code_sha256': code, 'weights_sha256': w, 'dino_repo': DINO_REPO, 'dino_source_tree_sha256': dino_src,
            'python': platform.python_version(),
            'torch': torch.__version__, 'numpy': np.__version__, 'device': dev, 'platform': platform.platform(),
            'protocol_sha256': fsha(PROTOCOL) if PROTOCOL.exists() else None,
            'code_changed_since_start': code_changed_since_start()}


# ---------------- data ----------------

class RawFabrid:
    """Eligible normal sources: the 507 frames flagged clean, with no mask and no test/defect patch
    (analysis/rawfabrid_source_frames.json; every read is hash-checked)."""
    name = 'rawfabrid'
    H, W = 1024, 1792

    def __init__(self):
        self.z = zipfile.ZipFile(DATA / 'RAW_FABRID.zip')
        self.man = json.loads((STUDY / 'manifests' / 'rawfabrid_manifest.json').read_text())
        self.src = json.loads((WS / 'analysis' / 'rawfabrid_source_frames.json').read_text())['frames']
        self.train_good = sorted(n.split('/')[-1] for n in self.z.namelist()
                                 if n.startswith('RAW_FABRID/MVTec/train/good/') and n.endswith('.png'))

    def units(self):
        return sorted(self.man['rolls'])

    def _img(self, member, want=None, mode='RGB'):
        b = self.z.read('RAW_FABRID/' + member)
        if want is not None and sha(b) != want:
            sys.exit(f'hash mismatch {member}')
        with Image.open(io.BytesIO(b)) as im:
            return im.convert(mode), sha(b)

    def source_frames(self, unit):
        return sorted(f for f, v in self.src.items() if v['roll'] != unit)

    def load_source(self, f):
        return self._img('images/' + f, self.src[f]['sha256'])[0]

    def tile_pool(self, unit):
        """Q1 pool: released train/good tiles whose parent is an eligible frame of another roll."""
        ok = set(self.source_frames(unit))
        return [t for t in self.train_good if t.rsplit('_', 2)[0] + '.png' in ok]

    def load_tile(self, t):
        return self._img('MVTec/train/good/' + t)

    def test_items(self, unit, limit):
        r = self.man['rolls'][unit]
        frames = sorted(r['frames'])
        if limit:
            frames = [f for f in frames if r['frames'][f]['defect']][:limit] + \
                     [f for f in frames if not r['frames'][f]['defect']][:limit]
        for f in frames:
            q = r['frames'][f]
            im = self._img('images/' + f, q['image_sha256'])[0]
            m = (np.asarray(self._img('masks/' + f, q['mask_sha256'], 'L')[0]) >= 128) if q['defect'] \
                else np.zeros(im.size[::-1], bool)
            yield f, bool(q['defect']), im, m

    def timing_items(self, unit):
        for f in self.source_frames(unit)[:3]:
            yield f, False, self.load_source(f), None


class Aitex:
    name = 'aitex'
    H, W = 256, 4096

    def __init__(self):
        self.root = DATA / 'AITEX'
        self.man = json.loads((STUDY / 'manifests' / 'aitex_manifest.json').read_text())
        self.imgs = self.man['images']

    def units(self):
        return ['aitex']

    def _rgb(self, n):
        r = self.imgs[n]
        p = self.root / r['path']
        if fsha(p) != r['sha256']:
            sys.exit(f'hash mismatch {n}')
        with Image.open(p) as im:
            return im.convert('RGB')

    def source_frames(self, unit):
        return sorted(n for n, r in self.imgs.items() if r['role'] == 'bank_train_clean')

    def load_source(self, n):
        return self._rgb(n)

    def test_items(self, unit, limit):
        test = sorted(n for n, r in self.imgs.items() if r['role'] in ('evaluation_defective', 'evaluation_clean'))
        if limit:
            d = [n for n in test if self.imgs[n]['role'] == 'evaluation_defective'][:limit]
            test = d + [n for n in test if self.imgs[n]['role'] == 'evaluation_clean'][:limit]
        for n in test:
            r = self.imgs[n]
            im = self._rgb(n)
            if r['role'] == 'evaluation_defective':
                for m in r['masks']:
                    if fsha(self.root / m['path']) != m['sha256']:
                        sys.exit(f'hash mismatch {m["path"]}')
                mask = C.decode_aitex([self.root / m['path'] for m in r['masks']])
            else:
                mask = np.zeros(im.size[::-1], bool)
            yield n, r['role'] == 'evaluation_defective', im, mask

    def timing_items(self, unit):
        for n in self.source_frames(unit)[:3]:
            yield n, False, self.load_source(n), None


DATASETS = {'rawfabrid': RawFabrid, 'aitex': Aitex}


# ---------------- features and banks ----------------

DINO_REPO = 'facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8'   # main since 3 Jun 2026


class PinnedDINO(M.DINO):
    """Protocol 5 DINOv2 extractor, with the hub source pinned to one commit (weights hash-checked separately)."""

    def __init__(self, device):
        self.net = torch.hub.load(DINO_REPO, 'dinov2_vits14', trust_repo=True).eval().to(device)
        self.device = device


def make_fam(name, dev):
    return M.WRN(dev) if name in ('wrn', 'wrn50') else PinnedDINO(dev)


def make_fams(names, dev):
    return {n: make_fam(n, dev) for n in names}


@torch.inference_mode()
def feats(fam, images):
    return fam.features(M.to_tensor(images))                 # (n, fh, fw, d)


def valid_idx(fam, fh, fw, h, w):
    return torch.nonzero(fam.valid(fh, fw, h, w).ravel()).flatten().numpy()


@torch.inference_mode()
def coreset(X, k, seed):
    """Protocol 5 greedy coreset (same formula, on CPU) with an explicit seed for projection and start."""
    old = M.SEED
    M.SEED = int(seed)
    try:
        return M.greedy_coreset(X, k, 'cpu', log=lambda *a: None)
    finally:
        M.SEED = old


@torch.inference_mode()
def sample_windows(fam, loader, windows, per, rng, batch=16):
    """windows: list of (source key, y, x, wh, ww). Per window, `per` valid positions drawn without replacement,
    in window order. Returns candidates (half precision, CPU) and the list of windows used."""
    out, rec, cache_key, frame = [], [], None, None
    groups = {}
    for wdw in windows:
        groups.setdefault((wdw[3], wdw[4]), []).append(wdw)
    for (wh, ww), ws in sorted(groups.items()):
        for s in range(0, len(ws), batch):
            crops = []
            for key, y, x, _, _ in ws[s:s + batch]:
                if key != cache_key:
                    frame, cache_key = loader(key), key
                crops.append(frame.crop((x, y, x + ww, y + wh)))
            f = feats(fam, crops)
            b, fh, fw, d = f.shape
            ok = valid_idx(fam, fh, fw, wh, ww)
            if len(ok) < per:
                raise ValueError(f'window {wh}x{ww} has {len(ok)} valid positions < {per}')
            f = f.reshape(b, fh * fw, d)
            for i in range(b):
                idx = np.sort(rng.choice(ok, per, replace=False))
                out.append(f[i, torch.from_numpy(idx).to(f.device)].half().cpu())
            rec += [list(w[:3]) for w in ws[s:s + batch]]
    return torch.cat(out), rec


def finish_bank(fam, X, coreset_seed, with_gauss):
    bank = coreset(X, R.BANK_SIZE, coreset_seed)
    mu = prec = None
    if with_gauss and fam.name == 'wrn50':
        mu, prec = M.SharedGauss.fit(X)
    return bank, mu, prec


def scorers_for(fam, bank, mu, prec, n_cand, dev, with_gauss):
    if fam.name == 'dino':
        return {'dino': M.DinoKNN(bank, dev)}
    s = {'patchcore': M.PatchCore(bank, dev)}
    if with_gauss:
        s['gauss'] = M.SharedGauss(mu, prec, n_cand, dev)
    return s


@torch.inference_mode()
def layout_fields(fam, scs_by_bank, image, wh, ww, batch=8):
    """One image, one layout. wh = ww = None: native full frame (R1). Otherwise an edge-aligned grid of wh x ww
    windows; window maps are restored to the window size and fused by maximum (one score per unique pixel).
    scs_by_bank: {bank tag: {scorer name: scorer}}. Features are computed once and scored against every bank."""
    w, h = image.size
    if wh is None:
        f = feats(fam, [image])
        _, fh, fw, d = f.shape
        q = f.reshape(-1, d)
        return {(bk, sn): fam.restore(sc(q).reshape(1, fh, fw), h, w)[0].cpu().numpy()
                for bk, scs in scs_by_bank.items() for sn, sc in scs.items()}
    coords = R.grid(h, w, wh, ww)
    maps = {(bk, sn): [] for bk, scs in scs_by_bank.items() for sn in scs}
    for s in range(0, len(coords), batch):
        cs = coords[s:s + batch]
        f = feats(fam, [image.crop((x, y, x + ww, y + wh)) for y, x in cs])
        n, fh, fw, d = f.shape
        q = f.reshape(-1, d)
        for bk, scs in scs_by_bank.items():
            for sn, sc in scs.items():
                maps[(bk, sn)] += list(fam.restore(sc(q).reshape(n, fh, fw), wh, ww).cpu().numpy())
    return {k: R.fuse_max(h, w, v, coords, wh, ww) for k, v in maps.items()}


# ---------------- output and resume ----------------

def save_unit(path_npz, hists, arms, meta):
    changed = code_changed_since_start()
    if changed and meta.get('stage') != 'timing':
        sys.exit(f'code changed on disk during the run ({changed}); {path_npz.name} not saved')
    meta.setdefault('provenance', {})
    if isinstance(meta['provenance'], dict):
        meta['provenance'] = dict(meta['provenance'], code_changed_since_start=changed)
    arrays = {}
    for name in arms:
        b, t, p, off = [], [], [], [0]
        for hh in hists:
            if name not in hh:
                sys.exit(f'missing arm {name}')
            hb, ht, hp = hh[name]
            b.append(hb); t.append(ht); p.append(hp); off.append(off[-1] + len(hb))
        arrays[f'{name}|bins'] = np.concatenate(b).astype(np.int32)
        arrays[f'{name}|tot'] = np.concatenate(t).astype(np.int64)
        arrays[f'{name}|pos'] = np.concatenate(p).astype(np.int64)
        arrays[f'{name}|off'] = np.asarray(off, np.int64)
    tmp = path_npz.with_name(path_npz.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    meta['arms'] = list(arms)
    meta['npz_sha256'] = fsha(tmp)
    path_npz.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    tmp.replace(path_npz)
    path_npz.with_suffix('.done').write_text(meta['npz_sha256'])


IDENTITY_KEYS = ('code_sha256', 'weights_sha256', 'dino_repo', 'protocol_sha256')


def unit_done(path_npz, expect, prov):
    """Resume only at unit boundaries and only into the same experiment.
    A unit counts as done only if its npz, json and completion record agree AND its metadata matches the current run:
    question, dataset, unit, family, seeds, the exact arm set, protocol/code/model identities, and every arm array is
    present and readable with one histogram per recorded image. A mismatching complete unit stops the run (it is never
    deleted automatically). Incomplete units (no completion record) are discarded and rerun from the same seeds."""
    done = path_npz.with_suffix('.done')
    js = path_npz.with_suffix('.json')
    if path_npz.exists() and done.exists() and js.exists():
        problems = []
        if fsha(path_npz) != done.read_text().strip():
            problems.append('npz does not match its completion record')
        meta = json.loads(js.read_text())
        for k, v in expect.items():
            got = meta.get('expected', {}).get(k)
            if (sorted(got) if isinstance(got, list) else got) != (sorted(v) if isinstance(v, list) else v):
                problems.append(f'{k}: recorded {str(got)[:80]} != expected {str(v)[:80]}')
        for k in IDENTITY_KEYS:
            if meta.get('provenance', {}).get(k) != prov.get(k):
                problems.append(f'provenance {k} differs from the current run')
        try:
            z = np.load(path_npz)
            n = len(meta['images'])
            for arm in expect['arms']:
                for part in ('bins', 'tot', 'pos', 'off'):
                    _ = z[f'{arm}|{part}']
                if len(z[f'{arm}|off']) != n + 1:
                    problems.append(f'{arm}: {len(z[f"{arm}|off"]) - 1} histograms for {n} images')
        except Exception as e:                      # unreadable or missing arrays
            problems.append(f'npz unreadable or incomplete: {e}')
        if problems:
            sys.exit(f'{path_npz.name}: completed output does not belong to this run: ' + '; '.join(problems[:5]))
        return True
    for stale in [path_npz.with_name(path_npz.stem + '.tmp.npz'), path_npz, js, done]:
        if stale.exists():
            log('discarding incomplete output', stale.name)
            stale.unlink()
    return False


def check_protocol(a):
    if a.timing:
        return
    want = WS / 'protocol' / 'REVISION_PROTOCOL.sha256'
    if not PROTOCOL.exists() or not want.exists() or fsha(PROTOCOL) != want.read_text().split()[0]:
        sys.exit('revision protocol is not frozen or does not match its recorded hash; only --timing may run')


def run_items(ds, unit, a):
    return ds.timing_items(unit) if a.timing else ds.test_items(unit, a.limit)


def stage_dir(q, a):
    d = OUT / q / ('timing' if a.timing else 'smoke' if a.limit else 'full')
    d.mkdir(parents=True, exist_ok=True)
    return d


def selected_units(ds, a, first):
    for u in ds.units():
        if a.units and u not in a.units:
            continue
        if a.timing and not a.units and u != first:
            continue
        yield u


# ---------------- Q1: five fresh bank fits; WRN-50 PatchCore-style + shared Gaussian; R1 vs R2(256) ----------------

def q1_bank(fam, ds, unit, base):
    rng, seeds = R.streams(base, f'q1|{ds.name}|{unit}')
    hashes = None
    if ds.name == 'rawfabrid':
        pool = ds.tile_pool(unit)
        n, per = R.candidate_plan(len(pool), R.wrn_positions(256, 256))
        pick = sorted(pool[i] for i in rng['select'].choice(len(pool), n, replace=False))
        hashes = {}

        def loader(t):
            im, h = ds.load_tile(t)
            hashes[t] = h
            return im
        windows = [(t, 0, 0, 256, 256) for t in pick]
    else:
        windows = [(f, y, x, 256, 256) for f in ds.source_frames(unit) for y, x in R.grid(256, 4096, 256, 256)]
        n, per = R.candidate_plan(len(windows), R.wrn_positions(256, 256))
        if n < len(windows):
            windows = [windows[i] for i in np.sort(rng['select'].choice(len(windows), n, replace=False))]
        loader = ds.load_source
    X, rec = sample_windows(fam, loader, windows, per, rng['sample'])
    bank, mu, prec = finish_bank(fam, X, seeds['coreset'], True)
    info = {'base_seed': base, 'stream_states': seeds, 'windows': len(windows), 'per_window': per,
            'candidates': int(len(X)), 'bank_sha256': M.digest(bank), 'sources': rec}
    if hashes is not None:
        info['tile_sha256'] = hashes
    return bank, mu, prec, len(X), info


def q1(a):
    dev = device()
    ds = DATASETS[a.dataset]()
    fam = M.WRN(dev)
    od = stage_dir('q1', a)
    prov = provenance(dev)
    arms = [f'{sn}|{lay}|f{i}' for sn in ('patchcore', 'gauss') for lay in ('R1', 'R2')
            for i in range(len(R.BASE_SEEDS))]
    for unit in selected_units(ds, a, ds.units()[0]):
        out = od / f'{ds.name}__{unit}.npz'
        expect = {'question': 'Q1', 'dataset': ds.name, 'unit': unit, 'family': 'wrn50',
                  'seeds': list(R.BASE_SEEDS), 'arms': arms}
        if unit_done(out, expect, prov):
            log(unit, 'done earlier, skipped')
            continue
        t0 = time.time()
        scs, binfo = {}, {}
        for i, base in enumerate(R.BASE_SEEDS):
            tb = time.time()
            bank, mu, prec, nc, info = q1_bank(fam, ds, unit, base)
            info['build_s'] = time.time() - tb
            scs[f'f{i}'] = scorers_for(fam, bank, mu, prec, nc, dev, True)
            binfo[f'f{i}'] = info
            log(unit, f'fit f{i} built {info["build_s"]:.0f}s', info['bank_sha256'][:12])
        hists, recs = [], []
        for j, (k, defect, im, mask) in enumerate(run_items(ds, unit, a)):
            w, h = im.size
            mask = np.zeros((h, w), bool) if mask is None else mask
            assert mask.shape == (h, w)
            tt = time.time()
            hh, lt = {}, {}
            for lay, geo in (('R1', (None, None)), ('R2', (256, 256))):
                ts = time.time()
                for (bk, sn), fld in layout_fields(fam, scs, im, *geo).items():
                    assert fld.shape == (h, w) and np.isfinite(fld).all()
                    hh[f'{sn}|{lay}|{bk}'] = C.hist(C.to_bins(fld), mask)
                lt[lay] = time.time() - ts
            hists.append(hh)
            recs.append({'id': k, 'defect': defect, 'defect_px': int(mask.sum()), 'size': [h, w],
                         'seconds': time.time() - tt, 'layout_seconds': lt})
            if (j + 1) % 10 == 0:
                log(unit, f'{j + 1} images {time.time() - t0:.0f}s')
        meta = {'question': 'Q1', 'dataset': ds.name, 'unit': unit, 'stage': od.name, 'expected': expect,
                'banks': binfo, 'images': recs, 'seconds': time.time() - t0, 'peak_rss_bytes': peak_rss_bytes(),
                'provenance': prov}
        save_unit(out, hists, arms, meta)
        log(unit, 'unit done', f'{time.time() - t0:.0f}s')


# ---------------- Q4: window size ----------------

SIZES = R.Q4_SIZES
Q4_FITS = R.Q4_FITS        # single source: rev_core.Q4_FITS (protocol section 6)


def q4_bank(fam, ds, unit, base, geo):
    rng, seeds = R.streams(base, f'q4|{ds.name}|{unit}|{fam.name}|{geo}')
    if geo == 'full':
        frames = ds.source_frames(unit)
        valid = R.dino_valid_per_window(ds.H, ds.W) if fam.name == 'dino' else R.wrn_positions(ds.H, ds.W)
        n, per = R.candidate_plan(len(frames), valid, min_windows=1)
        windows = [(f, 0, 0, ds.H, ds.W) for f in frames]
        if n < len(windows):
            windows = [windows[i] for i in np.sort(rng['select'].choice(len(windows), n, replace=False))]
        batch = 1
    else:
        wh, ww = geo
        allw = [(f, y, x, wh, ww) for f in ds.source_frames(unit) for y, x in R.grid(ds.H, ds.W, wh, ww)]
        valid = R.dino_valid_per_window(wh, ww) if fam.name == 'dino' else R.wrn_positions(wh, ww)
        n, per = R.candidate_plan(len(allw), valid)
        windows = [allw[i] for i in np.sort(rng['select'].choice(len(allw), n, replace=False))]
        batch = 16 if wh * ww <= 256 * 256 else 4
    X, rec = sample_windows(fam, ds.load_source, windows, per, rng['sample'], batch=batch)
    bank, _, _ = finish_bank(fam, X, seeds['coreset'], False)
    return bank, {'base_seed': base, 'geometry': geo, 'stream_states': seeds, 'windows': len(windows),
                  'per_window': per, 'candidates': int(len(X)), 'valid_per_window': valid,
                  'bank_sha256': M.digest(bank), 'sources': rec}


q4_arms = R.q4_arms


def q4(a):
    dev = device()
    ds = DATASETS[a.dataset]()
    fams = make_fams(a.families, dev)
    od = stage_dir('q4', a)
    sizes = SIZES[ds.name]
    prov = provenance(dev)
    for unit in selected_units(ds, a, ds.units()[0]):
        for fk, fam in fams.items():
            out = od / f'{ds.name}__{unit}__{fam.name}.npz'
            sn = 'dino' if fam.name == 'dino' else 'patchcore'
            arms = q4_arms(sn, sizes, len(Q4_FITS))
            expect = {'question': 'Q4', 'dataset': ds.name, 'unit': unit, 'family': fam.name,
                      'seeds': list(Q4_FITS), 'arms': arms, 'geometries': [list(g) for g in sizes] + ['full']}
            if unit_done(out, expect, prov):
                log(unit, fam.name, 'done earlier, skipped')
                continue
            t0 = time.time()
            scs, binfo = {}, {}
            for fi, base in enumerate(Q4_FITS):
                for geo in sizes + ['full']:
                    tb = time.time()
                    bank, info = q4_bank(fam, ds, unit, base, geo)
                    info['build_s'] = time.time() - tb
                    tag = f'B{geo[0]}x{geo[1]}' if geo != 'full' else 'Bfull'
                    scs[f'{tag}_f{fi}'] = scorers_for(fam, bank, None, None, 0, dev, False)
                    binfo[f'{tag}_f{fi}'] = info
                    log(unit, fam.name, tag, f'f{fi} built {info["build_s"]:.0f}s')
            hists, recs = [], []
            for j, (k, defect, im, mask) in enumerate(run_items(ds, unit, a)):
                w, h = im.size
                mask = np.zeros((h, w), bool) if mask is None else mask
                tt = time.time()
                hh, timing = {}, {}
                for lay, geo in [('R1', (None, None))] + [(f'R2_{wh}x{ww}', (wh, ww)) for wh, ww in sizes]:
                    ts = time.time()
                    for (bk, s), fld in layout_fields(fam, scs, im, *geo).items():
                        name = f'{s}|{lay}|{bk}'
                        if name in arms:
                            assert fld.shape == (h, w) and np.isfinite(fld).all()
                            hh[name] = C.hist(C.to_bins(fld), mask)
                    timing[lay] = time.time() - ts
                hists.append(hh)
                recs.append({'id': k, 'defect': defect, 'defect_px': int(mask.sum()), 'size': [h, w],
                             'seconds': time.time() - tt, 'layout_seconds': timing})
                if (j + 1) % 10 == 0:
                    log(unit, fam.name, f'{j + 1} images {time.time() - t0:.0f}s')
            meta = {'question': 'Q4', 'dataset': ds.name, 'unit': unit, 'family': fam.name, 'stage': od.name,
                    'expected': expect, 'banks': binfo, 'images': recs, 'seconds': time.time() - t0,
                    'peak_rss_bytes': peak_rss_bytes(), 'provenance': prov}
            save_unit(out, hists, arms, meta)
            log(unit, fam.name, 'unit done', f'{time.time() - t0:.0f}s')


# ---------------- Q2: E2 on AITEX (frozen E2 functions, AITEX adapter) ----------------

class AitexE2:
    """E2 adapter: candidate windows = the 256 x 256 grid tiles of the 60 clean bank strips (all strips, since
    there are fewer than E2's 80 sources); the 'full frame' is the whole 4096 x 256 strip."""

    def __init__(self):
        self.ds = Aitex()

    def bank_sources(self, unit, _):
        import p5_e2_bank_layout as E
        strips = self.ds.source_frames(unit)
        sources, cands = [], []
        for si, n in enumerate(strips[:E.N_SRC]):
            sources.append((n, lambda n=n: self.ds.load_source(n)))
            cands += [(si, y, x, None) for y, x in C.grid_layout(256, 4096, 256)]
        return sources, cands

    def check_tile(self, frame, y, x, t):
        return


def q2(a):
    import p5_e2_bank_layout as E
    dev = device()
    fams = {k: make_fam(v, dev) for k, v in E.FAMS.items()}
    adapter = AitexE2()
    od = stage_dir('q2', a)
    out = od / 'aitex__aitex.npz'
    prov = provenance(dev)
    expect = {'question': 'Q2', 'dataset': 'aitex', 'unit': 'aitex', 'family': 'D+W', 'seeds': list(E.SEEDS),
              'arms': list(E.ARMS)}
    if unit_done(out, expect, prov):
        log('done earlier')
        return
    t0 = time.time()
    sources, cands = adapter.bank_sources('aitex', None)
    scs, binfo = {}, {}
    for fk, fam in fams.items():
        banks, info = E.build_banks(fam, adapter, sources, cands)
        binfo[fk] = info
        scs[fk] = {(kind, s): E.scorer(fam, b, dev) for (kind, s), b in banks.items()}
        log('aitex', fam.name, 'banks ready', f'{time.time() - t0:.0f}s')
    hists, recs = [], []
    for j, (k, defect, im, mask) in enumerate(run_items(adapter.ds, 'aitex', a)):
        w, h = im.size
        mask = np.zeros((h, w), bool) if mask is None else mask
        hh, timing = {}, {}
        for fk, fam in fams.items():
            for lay in E.LAYOUTS:
                flds, tm = E.fields(fam, scs[fk], im, lay, dev)
                tm.pop('mem_bytes', None)            # sampled allocator figure: not reported
                timing[f'{fk}_{lay}'] = tm
                for (kind, s), fld in flds.items():
                    assert fld.shape == (h, w)
                    hh[E.arm(fk, kind, lay, s)] = C.hist(C.to_bins(fld), mask)
        hists.append(hh)
        recs.append({'id': k, 'defect': defect, 'defect_px': int(mask.sum()), 'size': [h, w], 'timing': timing})
        if (j + 1) % 10 == 0:
            log('aitex', f'{j + 1} images {time.time() - t0:.0f}s')
    meta = {'question': 'Q2', 'dataset': 'aitex', 'unit': 'aitex', 'stage': od.name, 'expected': expect,
            'banks': binfo, 'images': recs, 'seconds': time.time() - t0, 'peak_rss_bytes': peak_rss_bytes(),
            'provenance': prov}
    save_unit(out, hists, E.ARMS, meta)
    log('aitex unit done', f'{time.time() - t0:.0f}s')


# ---------------- Q3: greedy coreset vs random subsample, paired E2 windows, RAW-FABRID DINOv2 ----------------

Q3_PER = 320    # vectors per window for both bank kinds: <= 324 valid tokens of a 256 tile and <= the >= 324
                # full-frame cells whose centre lies inside the window. Every E2 window is used (178-241 per roll),
                # so each candidate pool holds 57,000-77,000 vectors, not 128,000 (see protocol, Q3).


def q3_candidates(manifest, unit):
    """E2's paired candidate windows for one roll, reproduced from the manifest alone (no images): 80 source frames
    drawn with seed 13018 among the frames that supply the roll's 1,000 released reference tiles, and all released
    reference tiles of those frames."""
    by = {}
    for t in manifest['rolls'][unit]['refs']:
        stem, a, b = t['patch_name'][:-4].rsplit('_', 2)
        by.setdefault(stem, []).append((int(a), int(b), t))
    stems = sorted(by)
    pick = np.sort(np.random.default_rng(13018).choice(len(stems), min(80, len(stems)), replace=False))
    cands = []
    for si, k in enumerate(pick):
        for a, b, t in sorted(by[stems[k]], key=lambda v: (v[0], v[1])):
            cands.append((si, 256 * a, 256 * b, t))
    return [stems[k] + '.png' for k in pick], cands


def q3_preflight(manifest, src):
    """Runs before any feature is computed: every roll's pool must supply Q3_PER vectors per window from its own
    windows (no sampling with replacement), and every source frame must be an eligible clean frame."""
    rep = {}
    for unit in sorted(manifest['rolls']):
        frames, cands = q3_candidates(manifest, unit)
        bad = [f for f in frames if f not in src]
        if bad:
            sys.exit(f'{unit}: Q3 source frames not in the eligible clean set: {bad[:3]}')
        rep[unit] = {'source_frames': len(frames), 'windows': len(cands), 'candidates_per_bank': len(cands) * Q3_PER}
        if len(cands) * Q3_PER < R.BANK_SIZE:
            sys.exit(f'{unit}: {len(cands)} windows x {Q3_PER} < bank size {R.BANK_SIZE}')
    return rep


@torch.inference_mode()
def q3_banks(fam, rf, ds, frames, cands, seed):
    """Paired tile / full-frame candidate pools from ALL E2 windows of the roll, then from each pool a random
    subsample and a greedy coreset of 10,240. Per seed: position sampling (tile, full), the paired random pick and
    the coreset start/projection change; the windows do not (all are used)."""
    import p5_e2_bank_layout as E
    ss = np.random.SeedSequence(seed).spawn(4)     # tile sampling, full sampling, random pick, coreset
    rngs = [np.random.default_rng(q) for q in ss[:3]]
    Xt, Xf, rec_w, rec_it, rec_jf = [], [], [], [], []
    for si, fname in enumerate(frames):
        frame = rf.load_source(fname)              # hash-checked against the eligibility file
        w, h = frame.size
        ff = feats(fam, [frame])
        _, fh, fw, d = ff.shape
        ff = ff.reshape(fh * fw, d)
        for ci in [i for i, c in enumerate(cands) if c[0] == si]:
            _, y, x, t = cands[ci]
            ds.check_tile(frame, y, x, t)          # released tile equals the frame crop, pixel for pixel
            ft = feats(fam, [frame.crop((x, y, x + 256, y + 256))])
            _, th, tw, _ = ft.shape
            ok_t = valid_idx(fam, th, tw, 256, 256)
            ok_f = torch.nonzero(E.cell_mask_in_box(fam, fh, fw, h, w, y, x).ravel()).flatten().numpy()
            if min(len(ok_t), len(ok_f)) < Q3_PER:
                raise ValueError(f'window {fname} {y},{x}: {len(ok_t)}/{len(ok_f)} valid positions < {Q3_PER}')
            it = np.sort(rngs[0].choice(ok_t, Q3_PER, replace=False))
            jf = np.sort(rngs[1].choice(ok_f, Q3_PER, replace=False))
            Xt.append(ft.reshape(th * tw, d)[torch.from_numpy(it).to(ft.device)].half().cpu())
            Xf.append(ff[torch.from_numpy(jf).to(ff.device)].half().cpu())
            rec_w.append([fname, y, x]); rec_it.append(it); rec_jf.append(jf)
    n = len(rec_w) * Q3_PER
    keep = np.sort(rngs[2].choice(n, R.BANK_SIZE, replace=False))     # same rows for both kinds (paired)
    cs = int(ss[3].generate_state(1)[0])
    out, info = {}, {}
    for kind, X in (('Btile', torch.cat(Xt)), ('Bfull', torch.cat(Xf))):
        out[(kind, 'rand')] = X[torch.from_numpy(keep)].float()
        out[(kind, 'greedy')] = coreset(X, R.BANK_SIZE, cs)
        for sel in ('rand', 'greedy'):
            info[f'{kind}_{sel}'] = {'sha256': M.digest(out[(kind, sel)]), 'candidates': int(len(X))}
    info.update({'windows': len(rec_w), 'per_window': Q3_PER, 'coreset_seed': cs, 'seed': seed,
                 'window_list': rec_w})
    idx = {f's{seed}|tile_positions': np.stack(rec_it).astype(np.int16),
           f's{seed}|full_positions': np.stack(rec_jf).astype(np.int32), f's{seed}|random_pick': keep.astype(np.int32)}
    return out, info, idx


def q3(a):
    import p5_e2_bank_layout as E
    dev = device()
    manifest = json.loads((STUDY / 'manifests' / 'rawfabrid_manifest.json').read_text())
    rf = RawFabrid()
    pre = q3_preflight(manifest, rf.src)
    log('Q3 preflight', pre)
    fam = PinnedDINO(dev)
    ds = E.RawFabrid(DATA / 'RAW_FABRID.zip', manifest)
    od = stage_dir('q3', a)
    prov = provenance(dev)
    arms = sorted(f'dino|{lay}|{kind}_{sel}_s{s}' for lay in ('R1', 'R2') for kind in ('Btile', 'Bfull')
                  for sel in ('rand', 'greedy') for s in E.SEEDS)
    for unit in sorted(manifest['rolls']):
        if a.units and unit not in a.units:
            continue
        if a.timing and not a.units and unit != 'Rollo1A':
            continue
        out = od / f'rawfabrid__{unit}.npz'
        expect = {'question': 'Q3', 'dataset': 'rawfabrid', 'unit': unit, 'family': 'dino', 'seeds': list(E.SEEDS),
                  'arms': arms, 'per_window': Q3_PER}
        if unit_done(out, expect, prov):
            log(unit, 'done earlier, skipped')
            continue
        t0 = time.time()
        frames, cands = q3_candidates(manifest, unit)
        scs, binfo, idx_all = {}, {}, {}
        for s in E.SEEDS:
            banks, info, idx = q3_banks(fam, rf, ds, frames, cands, s)
            binfo[f's{s}'] = info
            idx_all.update(idx)
            for (kind, sel), b in banks.items():
                scs[f'{kind}_{sel}_s{s}'] = {'dino': M.DinoKNN(b, dev)}
            log(unit, f'seed {s} banks ready {time.time() - t0:.0f}s')
        np.savez_compressed(od / f'rawfabrid__{unit}__sampling.npz', **idx_all)
        hists, recs = [], []
        for j, (k, defect, im, mask) in enumerate(run_items(rf, unit, a)):
            w, h = im.size
            mask = np.zeros((h, w), bool) if mask is None else mask
            hh = {}
            for lay, geo in (('R1', (None, None)), ('R2', (256, 256))):
                for (bk, sn), fld in layout_fields(fam, scs, im, *geo).items():
                    assert fld.shape == (h, w) and np.isfinite(fld).all()
                    hh[f'{sn}|{lay}|{bk}'] = C.hist(C.to_bins(fld), mask)
            hists.append(hh)
            recs.append({'id': k, 'defect': defect, 'defect_px': int(mask.sum()), 'size': [h, w]})
            if (j + 1) % 10 == 0:
                log(unit, f'{j + 1} images {time.time() - t0:.0f}s')
        meta = {'question': 'Q3', 'dataset': 'rawfabrid', 'unit': unit, 'stage': od.name, 'expected': expect,
                'banks': binfo, 'source_frames': frames,
                'sampling_npz_sha256': fsha(od / f'rawfabrid__{unit}__sampling.npz'), 'images': recs,
                'seconds': time.time() - t0, 'peak_rss_bytes': peak_rss_bytes(), 'provenance': prov}
        save_unit(out, hists, arms, meta)
        log(unit, 'unit done', f'{time.time() - t0:.0f}s')


def preflight(a):
    """Manifest-only feasibility for every unit (no image is read): Q1 pools, Q3 windows, Q4 candidate plans."""
    manifest = json.loads((STUDY / 'manifests' / 'rawfabrid_manifest.json').read_text())
    rf = RawFabrid()
    out = {'q3': q3_preflight(manifest, rf.src), 'q1': {}, 'q4': {}}
    for u in rf.units():
        pool = rf.tile_pool(u)
        out['q1'][u] = dict(zip(('windows', 'per_window'), R.candidate_plan(len(pool), R.wrn_positions(256, 256))),
                            pool=len(pool), source_frames=len(rf.source_frames(u)))
        for fam in ('wrn50', 'dino'):
            for g in SIZES['rawfabrid'] + ['full']:
                if g == 'full':
                    avail = len(rf.source_frames(u)); H, W = rf.H, rf.W
                    valid = R.dino_valid_per_window(H, W) if fam == 'dino' else R.wrn_positions(H, W)
                    n, k = R.candidate_plan(avail, valid, min_windows=1)
                else:
                    avail = len(rf.source_frames(u)) * len(R.grid(rf.H, rf.W, *g))
                    valid = R.dino_valid_per_window(*g) if fam == 'dino' else R.wrn_positions(*g)
                    n, k = R.candidate_plan(avail, valid)
                out['q4'][f'{u}|{fam}|{g}'] = {'available': avail, 'windows': n, 'per_window': k, 'valid': valid}
    ai = Aitex()
    strips = ai.source_frames('aitex')
    out['q1']['aitex'] = dict(zip(('windows', 'per_window'), R.candidate_plan(len(strips) * 16, 1024)), strips=len(strips))
    for fam in ('wrn50', 'dino'):
        for g in SIZES['aitex'] + ['full']:
            if g == 'full':
                valid = R.dino_valid_per_window(256, 4096) if fam == 'dino' else R.wrn_positions(256, 4096)
                n, k = R.candidate_plan(len(strips), valid, min_windows=1); avail = len(strips)
            else:
                avail = len(strips) * len(R.grid(256, 4096, *g))
                valid = R.dino_valid_per_window(*g) if fam == 'dino' else R.wrn_positions(*g)
                n, k = R.candidate_plan(avail, valid)
            out['q4'][f'aitex|{fam}|{g}'] = {'available': avail, 'windows': n, 'per_window': k, 'valid': valid}
    p = OUT / 'preflight.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    log('preflight passed for all units; written to', p)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('question', choices=('q1', 'q2', 'q3', 'q4', 'preflight'))
    ap.add_argument('--dataset', choices=tuple(DATASETS), default='rawfabrid')
    ap.add_argument('--families', nargs='+', default=['wrn'], choices=('wrn', 'dino'))
    ap.add_argument('--units', nargs='*')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--timing', action='store_true')
    args = ap.parse_args()
    if args.question == 'preflight':
        preflight(args)
        sys.exit(0)
    check_protocol(args)
    torch.manual_seed(M.SEED)
    torch.set_num_threads(4)
    {'q1': q1, 'q2': q2, 'q3': q3, 'q4': q4}[args.question](args)
