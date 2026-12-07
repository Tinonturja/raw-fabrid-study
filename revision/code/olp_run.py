"""OLP extension runner (protocol section 10): WRN-50 PatchCore-style (primary) and shared Gaussian (secondary),
R1 native full frame versus R2 edge-aligned 256 x 256 grid with max fusion, leave-one-scan-out banks within fabric,
front-light RGB only.

Usage (from the revision folder):
  python code/olp_run.py --root DATA [--fabrics Textile_8 ...] [--timing] [--limit N]
DATA holds <fabric>/dataset.json and the front-light PNGs (code/olp_fetch.py) plus DATA/FILES.sha256. Smoke and full
runs also need --manifest code/olp_frontlight_manifest.sha256 (frozen, identical on the Mac and Kaggle); every image
read is checked against it, and its hash is recorded, so units scored on either platform share one data identity.
Each fabric is run entirely on the platform protocol section 10.7 assigns to it (--fabrics).
--timing: training images only. For the first held-out scan of each selected fabric, the bank is built from the
  defect-free images of the other scans that are present locally, and three of those same bank-source images are
  scored (no test image, mask or annotation geometry is read). Output: results/olp/timing/.
--dump (with --timing): also write <unit>__agree.npz (coreset indices, every 64th candidate, Gaussian mean, fields at
  stride 4) for the Mac-Kaggle agreement check (code/olp_agree.py).
--limit N: smoke test on N faulty + N clean pairs per held-out scan; allowed only after the freeze (results/olp/smoke/).
--build-banks DIR: build (do not score) every bank of the selected fabrics' folds and save each fold's banks as
  DIR/<fabric>__<scan>.pt, listed with its SHA-256 in DIR/BANKS.sha256. Protocol 10.7 (revised): every OLP bank is
  built on the Mac (olp_core.BANK_PLATFORM), so the greedy coreset never depends on the scoring platform.
--banks DIR: score with the banks saved by --build-banks instead of building them; each file is checked against
  DIR/BANKS.sha256, its fold, seeds, source images, tensor digests and the builder's code and weights hashes.
Full runs need the frozen protocol (results/olp/full/). Resume rules are those of rev_run (unit boundaries only).
"""
import argparse, hashlib, json, platform, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_run as S          # noqa: E402  (shared bank, layout, output and resume code)
import olp_core as O         # noqa: E402

C, M, R = S.C, S.M, S.R
Image.MAX_IMAGE_PIXELS = None
TIMING_FITS = (23017, 23027, 23037)      # candidate seeds for the compute rule (protocol 10.7); timing only
OLP_FILES = ('olp_core.py', 'olp_run.py', 'olp_fetch.py', 'olp_analyze.py')


def olp_code_hashes():
    here = Path(__file__).resolve().parent
    return {n: (S.fsha(here / n) if (here / n).exists() else None) for n in OLP_FILES}


OLP_CODE_AT_START = olp_code_hashes()


def provenance(dev, root, manifest=None):
    p = S.provenance(dev)
    p['code_sha256'] = dict(p['code_sha256'], **OLP_CODE_AT_START)
    man = Path(manifest) if manifest else Path(root) / 'FILES.sha256'
    p['olp_files_manifest_sha256'] = S.fsha(man) if man.exists() else None
    p['olp_manifest_is_canonical'] = bool(manifest)
    p['platform'] = 'kaggle' if Path('/kaggle').exists() else platform.node() or 'local'
    return p


def changed():
    """OLP code files changed on disk since import (rev_run.save_unit checks the revision files itself)."""
    now = olp_code_hashes()
    return sorted(k for k in now if now[k] != OLP_CODE_AT_START[k])


def accelerator_info(dev):
    info = {'device': dev, 'torch': torch.__version__}
    if dev == 'cuda':
        info.update(name=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(),
                    max_memory_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                    max_memory_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                    total_memory_bytes=int(torch.cuda.get_device_properties(0).total_memory))
    elif dev == 'mps':
        info.update(driver_allocated_bytes_at_end=int(torch.mps.driver_allocated_memory()))
    return info


def read_manifest(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            h, p = line.split(None, 1)
            out[p] = h                                      # later lines win (re-fetch)
    return out


class Olp:
    """Images under root, checked against the canonical frozen manifest when one is given (scoring runs), otherwise
    against root/FILES.sha256 (timing). Local fetch hashes must agree with the canonical ones."""
    def __init__(self, root, manifest=None):
        self.root = Path(root)
        local = read_manifest(self.root / 'FILES.sha256')
        if manifest:
            self.hashes = read_manifest(manifest)
            bad = [p for p, h in local.items() if p in self.hashes and self.hashes[p] != h]
            if bad:
                sys.exit(f'{len(bad)} fetched files differ from the canonical manifest, e.g. {bad[0]}')
            self.present_set = {p for p in local if p in self.hashes}
        else:
            self.hashes = local
            self.present_set = set(local)

    def rel(self, fabric, iid):
        return f'{fabric}/{iid}'

    def present(self, fabric, iid):
        return self.rel(fabric, iid) in self.present_set and (self.root / fabric / iid).exists()

    def load(self, fabric, iid):
        rel = self.rel(fabric, iid)
        b = (self.root / rel).read_bytes()
        if rel not in self.hashes or hashlib.sha256(b).hexdigest() != self.hashes[rel]:
            sys.exit(f'hash mismatch or unlisted file {rel}')
        import io
        with Image.open(io.BytesIO(b)) as im:
            assert im.size == (O.W, O.H) and im.mode == 'RGB', (rel, im.size, im.mode)
            return im.convert('RGB')


BANK_SHARED_CODE = ('rev_core.py', 'rev_run.py', 'p5_core.py', 'p5_models.py', 'olp_core.py', 'olp_run.py')


def bank_file(bdir, fabric, scan):
    return Path(bdir) / f'{fabric}__{scan}.pt'


def save_banks(bdir, fabric, scan, fits, built, prov):
    """built: {'f0': (bank, mu, prec, n_candidates, info), ...}. Writes the file atomically, then lists its hash."""
    bdir = Path(bdir); bdir.mkdir(parents=True, exist_ok=True)
    plain = lambda x: json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    obj = {'fabric': fabric, 'scan': scan, 'seeds': list(fits), 'provenance': plain(prov),
           'fits': {k: {'bank': b.cpu().contiguous(), 'mu': mu.cpu().contiguous(), 'prec': pr.cpu().contiguous(),
                        'n_candidates': int(nc), 'info': plain(info)} for k, (b, mu, pr, nc, info) in built.items()}}
    out = bank_file(bdir, fabric, scan)
    tmp = out.with_suffix('.pt.tmp')
    torch.save(obj, tmp)
    h = S.fsha(tmp)
    tmp.rename(out)
    with open(bdir / 'BANKS.sha256', 'a') as fh:
        fh.write(f'{h}  {out.name}\n')
    return h


def banks_listed(bdir):
    f = Path(bdir) / 'BANKS.sha256'
    return read_manifest(f) if f.exists() else {}


def load_banks(bdir, fabric, scan, fits, sources, prov):
    """Prebuilt banks for one fold, verified; returns ({'f0': (bank, mu, prec, n, info)}, file sha256)."""
    out = bank_file(bdir, fabric, scan)
    listed = banks_listed(bdir).get(out.name)
    if not out.exists() or listed is None:
        sys.exit(f'no listed prebuilt banks for {fabric}__{scan} in {bdir}')
    h = S.fsha(out)
    if h != listed:
        sys.exit(f'{out.name}: SHA-256 {h[:12]} differs from BANKS.sha256 {listed[:12]}')
    obj = torch.load(out, map_location='cpu', weights_only=True)
    if (obj['fabric'], obj['scan'], obj['seeds']) != (fabric, scan, list(fits)):
        sys.exit(f'{out.name}: fold or seeds differ ({obj["fabric"]}, {obj["scan"]}, {obj["seeds"]})')
    bp = obj['provenance']
    for n in BANK_SHARED_CODE:
        if bp['code_sha256'].get(n) != prov['code_sha256'].get(n):
            sys.exit(f'{out.name}: built with a different {n}')
    wk = 'wide_resnet50_2-95faca4d.pth'
    if bp['weights_sha256'].get(wk) is None or bp['weights_sha256'].get(wk) != prov['weights_sha256'].get(wk):
        sys.exit(f'{out.name}: built with different weights')
    built = {}
    for i, base in enumerate(fits):
        e = obj['fits'][f'f{i}']
        info = dict(e['info'])
        if info['base_seed'] != base:
            sys.exit(f'{out.name}: fit f{i} has seed {info["base_seed"]}, expected {base}')
        if {r[0] for r in info['sources']} - set(sources) or info['n_source_images'] != len(sources):
            sys.exit(f'{out.name}: fit f{i} source images differ from the fold')
        for t, key in ((e['bank'], 'bank_sha256'), (e['mu'], 'mu_sha256'), (e['prec'], 'prec_sha256')):
            if M.digest(t) != info[key]:
                sys.exit(f'{out.name}: fit f{i} {key} does not match its tensor')
        info['prebuilt'] = {'file': out.name, 'file_sha256': h, 'builder_platform': bp.get('platform'),
                            'builder_device': bp.get('device'), 'builder_torch': bp.get('torch')}
        built[f'f{i}'] = (e['bank'], e['mu'], e['prec'], e['n_candidates'], info)
    return built, h


def build_bank(fam, ds, fabric, scan, sources, base, dump=None):
    rng, seeds = R.streams(base, f'olp|{fabric}|{scan}')
    allw = [(iid, y, x, O.WINDOW, O.WINDOW) for iid in sources for y, x in R.grid(O.H, O.W, O.WINDOW, O.WINDOW)]
    n, per = R.candidate_plan(len(allw), R.wrn_positions(O.WINDOW, O.WINDOW))
    windows = [allw[i] for i in np.sort(rng['select'].choice(len(allw), n, replace=False))]
    X, rec = S.sample_windows(fam, lambda iid: ds.load(fabric, iid), windows, per, rng['sample'])
    bank, mu, prec = S.finish_bank(fam, X, seeds['coreset'], True)
    if dump is not None:
        pos = {X[i].numpy().tobytes(): i for i in range(len(X))}
        sel = np.array([pos[r.half().numpy().tobytes()] for r in bank.cpu()], np.int64)
        dump[f'f{base}|coreset_index'] = sel
        dump[f'f{base}|X_every64'] = X[::64].numpy()
        dump[f'f{base}|mu'] = mu.float().cpu().numpy() if hasattr(mu, 'cpu') else np.asarray(mu, np.float32)
    info = {'base_seed': base, 'stream_states': seeds, 'n_source_images': len(sources), 'windows': len(windows),
            'per_window': per, 'candidates': int(len(X)), 'bank_sha256': M.digest(bank), 'sources': rec,
            'mu_sha256': M.digest(mu.float()), 'prec_sha256': M.digest(prec.float())}
    return bank, mu, prec, len(X), info


@torch.inference_mode()
def run(a):
    dev = S.device()
    stage = 'timing' if a.timing else 'smoke' if a.limit else 'full'
    if a.build_banks and Path('/kaggle').exists() and O.BANK_PLATFORM == 'mac':
        sys.exit('protocol 10.7: OLP banks are built on the Mac only')
    if stage != 'timing':
        S.check_protocol(a)
        if not a.manifest:
            sys.exit('scoring runs need --manifest (the frozen canonical manifest)')
    ds = Olp(a.root, a.manifest)
    od = Path(a.out) / stage if a.out else S.OUT / 'olp' / stage
    od.mkdir(parents=True, exist_ok=True)
    fam = M.WRN(dev)
    prov = provenance(dev, a.root, a.manifest)
    fits = TIMING_FITS[:a.fits] if a.fits else O.OLP_FITS
    arms = O.arms(len(fits))
    for fabric in (a.fabrics or O.ELIGIBLE):
        scans, ann, _ = O.load_fabric(a.root, fabric)
        for scan, (items, sources) in O.folds(scans).items():
            if a.timing:
                sources = [s for s in sources if ds.present(fabric, s)]
                items = [(s, False, None) for s in sources[:3]]
            if a.build_banks:
                bf = bank_file(a.build_banks, fabric, scan)
                if bf.exists() and banks_listed(a.build_banks).get(bf.name) == S.fsha(bf):
                    S.log(fabric, scan, 'banks built earlier, skipped')
                else:
                    built = {}
                    for i, base in enumerate(fits):
                        tb = time.time()
                        bank, mu, prec, nc, info = build_bank(fam, ds, fabric, scan, sources, base)
                        info['build_s'] = time.time() - tb
                        built[f'f{i}'] = (bank, mu, prec, nc, info)
                        S.log(fabric, scan, f'fit f{i} built {info["build_s"]:.0f}s', info['bank_sha256'][:12])
                    ch = changed()
                    if ch and stage != 'timing':
                        sys.exit(f'code changed on disk during the run ({ch}); banks not saved')
                    h = save_banks(a.build_banks, fabric, scan, fits, built, prov)
                    S.log(fabric, scan, 'banks saved', h[:12])
                if a.timing:
                    break
                continue
            out = od / f'{fabric}__{scan}.npz'
            expect = {'question': 'OLP', 'dataset': 'olp', 'unit': f'{fabric}__{scan}', 'family': 'wrn50',
                      'seeds': list(fits), 'arms': arms}
            if S.unit_done(out, expect, prov):
                S.log(fabric, scan, 'done earlier, skipped')
                if a.timing:
                    break
                continue
            t0 = time.time()
            dump = {} if (a.timing and a.dump) else None
            if dev == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            scs, binfo = {}, {}
            if a.banks:
                tb = time.time()
                built, bh = load_banks(a.banks, fabric, scan, fits, sources, prov)
                for k, (bank, mu, prec, nc, info) in built.items():
                    info['load_s'] = time.time() - tb
                    scs[k] = S.scorers_for(fam, bank, mu, prec, nc, dev, True)
                    binfo[k] = info
                S.log(fabric, scan, 'prebuilt banks loaded', bh[:12])
            else:
                for i, base in enumerate(fits):
                    tb = time.time()
                    bank, mu, prec, nc, info = build_bank(fam, ds, fabric, scan, sources, base, dump)
                    info['build_s'] = time.time() - tb
                    scs[f'f{i}'] = S.scorers_for(fam, bank, mu, prec, nc, dev, True)
                    binfo[f'f{i}'] = info
                    S.log(fabric, scan, f'fit f{i} built {info["build_s"]:.0f}s', info['bank_sha256'][:12])
            if a.limit:
                items = [x for x in items if x[1]][:a.limit] + [x for x in items if not x[1]][:a.limit]
            hists, recs = [], []
            for j, (iid, faulty, jid) in enumerate(items):
                tt = time.time()
                im = ds.load(fabric, iid)
                mask = np.zeros((O.H, O.W), bool) if a.timing else O.image_mask(ann, jid)
                if not a.timing:
                    assert bool(mask.any()) == faulty, iid
                hh, lt = {}, {}
                for lay, geo in (('R1', (None, None)), ('R2', (O.WINDOW, O.WINDOW))):
                    ts = time.time()
                    for (bk, sn), fld in S.layout_fields(fam, scs, im, *geo).items():
                        assert fld.shape == (O.H, O.W) and np.isfinite(fld).all()
                        hh[f'{sn}|{lay}|{bk}'] = C.hist(C.to_bins(fld), mask)
                        if dump is not None:
                            dump[f'field|{sn}|{lay}|{bk}|{j}'] = fld[::4, ::4].astype(np.float32)
                    lt[lay] = time.time() - ts
                hists.append(hh)
                recs.append({'id': iid, 'defect': bool(faulty), 'defect_px': int(mask.sum()), 'size': [O.H, O.W],
                             'image_sha256': ds.hashes[ds.rel(fabric, iid)], 'seconds': time.time() - tt,
                             'layout_seconds': lt})
                if (j + 1) % 10 == 0:
                    S.log(fabric, scan, f'{j + 1}/{len(items)} images {time.time() - t0:.0f}s')
            ch = changed()
            if ch and stage != 'timing':
                sys.exit(f'code changed on disk during the run ({ch}); {out.name} not saved')
            meta = {'question': 'OLP', 'dataset': 'olp', 'unit': f'{fabric}__{scan}', 'fabric': fabric, 'scan': scan,
                    'stage': stage, 'expected': expect, 'banks': binfo, 'images': recs,
                    'seconds': time.time() - t0, 'peak_rss_bytes': S.peak_rss_bytes(),
                    'accelerator': accelerator_info(dev),
                    'provenance': dict(prov, olp_code_changed_since_start=ch)}
            S.save_unit(out, hists, arms, meta)
            if dump is not None:
                np.savez_compressed(od / f'{fabric}__{scan}__agree.npz', **dump)
            S.log(fabric, scan, 'unit done', f'{time.time() - t0:.0f}s')
            if a.timing:
                break                                        # one fold per fabric is enough for timing


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--fabrics', nargs='*')
    ap.add_argument('--timing', action='store_true')
    ap.add_argument('--manifest', help='canonical front-light manifest (required for smoke and full runs)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dump', action='store_true', help='timing only: also save coreset indices, a candidate '
                    'subsample and fields at stride 4 for the cross-platform agreement check')
    ap.add_argument('--fits', type=int, default=0, help='timing only: number of fits (1 to 3) to time; '
                    'scoring runs always use olp_core.OLP_FITS')
    ap.add_argument('--out', help='output folder (default: results/olp/<stage> under the revision folder)')
    ap.add_argument('--build-banks', metavar='DIR', help='build and save every bank of the selected folds; no scoring')
    ap.add_argument('--banks', metavar='DIR', help='score with banks saved by --build-banks (verified)')
    a = ap.parse_args()
    if (a.dump or a.fits) and not a.timing:
        sys.exit('--dump and --fits are for training-only timing runs')
    if a.build_banks and (a.banks or a.dump or a.limit):
        sys.exit('--build-banks only builds banks (no --banks, --dump or --limit)')
    if a.fits not in (0, 1, 2, 3):
        sys.exit('--fits must be 1, 2 or 3')
    if a.fabrics:
        bad = [f for f in a.fabrics if f not in O.ELIGIBLE]
        if bad:
            sys.exit(f'not eligible: {bad}')
    torch.manual_seed(M.SEED)
    run(a)
