"""Unregistered baseline (DESIGN.md, phase 2): anomalib PatchCore, A_default and A_tiled, on the Protocol 5
RAW-FABRID (7 rolls, leave-roll-out sources) and AITEX (pooled strips) test sets. Uses the frozen revision data
adapters (rev_run.RawFabrid / rev_run.Aitex; every image and mask read is hash-checked against the frozen manifests).

Usage on Kaggle: python rf_aitex_patchcore_baseline.py --data DIR --dataset rawfabrid|aitex [--limit N] [--units ...]
DIR holds datasets/RAW_FABRID.zip, datasets/AITEX/, study/manifests/*.json, analysis/rawfabrid_source_frames.json.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_core as C                        # noqa: E402
import rev_run as S                        # noqa: E402
import tsf_patchcore_baseline as B         # noqa: E402  (same model, transforms, fit and seeds as phase 1)

SIDE = 256


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


@torch.no_grad()
def score_default(model, tf, img, dev, H, W):
    out = model(tf(img.unsqueeze(0)).to(dev))
    amap = F.interpolate(out.anomaly_map.float(), size=(H, W), mode='bilinear', align_corners=False)[0, 0]
    return amap.cpu().numpy(), float(out.pred_score.reshape(-1)[0])


@torch.no_grad()
def score_tiled(model, tf, img, dev, H, W):
    coords = C.grid_layout(H, W, SIDE)
    maps = []
    for k in range(0, len(coords), 16):
        part = coords[k:k + 16]
        x = torch.stack([img[:, y:y + SIDE, xx:xx + SIDE] for y, xx in part])
        out = model(tf(x).to(dev))
        maps += [m[0].float().cpu().numpy() for m in out.anomaly_map]
    field = C.fuse_max(H, W, maps, coords, SIDE)
    return field, float(field.max())


def run_unit(ds, unit, dev, limit, od):
    path = od / f'{ds.name}__{unit}.npz'
    if path.exists() and path.with_suffix('.json').exists():
        log(unit, 'done earlier'); return
    t0 = time.time()
    H, W = ds.H, ds.W
    src = ds.source_frames(unit)
    rng = np.random.default_rng(B.SEED)
    pick = np.sort(rng.choice(len(src), min(B.N_TRAIN, len(src)), replace=False))
    grid = C.grid_layout(H, W, SIDE)
    tile_pick = [grid[int(rng.integers(len(grid)))] for _ in pick]
    tf_def, tf_tile = B.default_transform(), B.norm_only()
    models, info = {}, {}
    for arm in B.ARMS:
        m = B.make_model(dev)

        def batches(arm=arm):
            buf = []
            for k, (y, x) in zip(pick, tile_pick):
                im = B.to_tensor(ds.load_source(src[k]))
                assert tuple(im.shape[1:]) == (H, W), (src[k], im.shape)
                buf.append(tf_def(im.unsqueeze(0))[0] if arm == 'A_default' else tf_tile(im[:, y:y + SIDE, x:x + SIDE]))
                if len(buf) == 16:
                    yield torch.stack(buf).to(dev); buf = []
            if buf:
                yield torch.stack(buf).to(dev)
        tb = time.time()
        n = B.fit(m, batches())
        models[arm] = m
        info[arm] = {'bank_size': n, 'bank_sha256': B.bank_digest(m), 'fit_seconds': time.time() - tb}
        log(unit, arm, 'bank', n, f'{time.time() - tb:.0f}s')
    info['train_sources'] = [[str(src[k]), int(y), int(x)] for k, (y, x) in zip(pick, tile_pick)]
    hists = {a: [] for a in B.ARMS}
    scores = {a: [] for a in B.ARMS}
    recs = []
    for name, defect, im, mask in ds.test_items(unit, limit):
        t = B.to_tensor(im)
        for arm in B.ARMS:
            fn, tf = (score_default, tf_def) if arm == 'A_default' else (score_tiled, tf_tile)
            fld, sc = fn(models[arm], tf, t, dev, H, W)
            hists[arm].append(C.hist(C.to_bins(fld), mask))
            scores[arm].append(sc)
        recs.append({'id': str(name), 'defect': bool(defect), 'defect_px': int(mask.sum())})
        if len(recs) % 50 == 0:
            log(unit, len(recs), 'images', f'{time.time() - t0:.0f}s')
    labels = np.array([r['defect'] for r in recs])
    res, arrays = {}, {}
    for arm in B.ARMS:
        Tm, Pm = C.dense(hists[arm])
        res[arm] = {'pixel_ap': float(C.ap_from_hist(Tm.sum(0), Pm.sum(0))), 'image_auroc': C.auroc(scores[arm], labels)}
        arrays[f'{arm}|tot'] = Tm.sum(0); arrays[f'{arm}|pos'] = Pm.sum(0)
        arrays[f'{arm}|img_tot'] = Tm; arrays[f'{arm}|img_pos'] = Pm
        arrays[f'{arm}|img_score'] = np.array(scores[arm])
    import anomalib
    here = Path(__file__).resolve().parent
    meta = {'dataset': ds.name, 'unit': unit, 'stage': od.name,
            'design_sha256': hashlib.sha256((here / 'DESIGN.md').read_bytes()).hexdigest(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'phase1_script_sha256': hashlib.sha256((here / 'tsf_patchcore_baseline.py').read_bytes()).hexdigest(),
            'anomalib': anomalib.__version__, 'torch': torch.__version__, 'device': dev,
            'gpu': torch.cuda.get_device_name(0) if dev == 'cuda' else None,
            'n_train': int(len(pick)), 'banks': info, 'images': recs, 'results': res, 'seconds': time.time() - t0}
    tmp = od / f'.{ds.name}__{unit}.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    tmp.replace(path)
    log(unit, 'done', json.dumps(res), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--dataset', choices=('rawfabrid', 'aitex'), required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--units', nargs='*', default=None)
    ap.add_argument('--out', default='/kaggle/working/patchcore_baseline')
    a = ap.parse_args()
    d = Path(a.data)
    S.WS, S.STUDY, S.DATA = d, d / 'study', d / 'datasets'
    torch.manual_seed(B.SEED)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = S.DATASETS[a.dataset]()
    od = Path(a.out) / ('smoke' if a.limit else 'full'); od.mkdir(parents=True, exist_ok=True)
    units = a.units or ds.units()
    log('device', dev, 'dataset', a.dataset, 'units', units)
    for u in units:
        run_unit(ds, u, dev, a.limit, od)
    log('ALL DONE', a.dataset)
