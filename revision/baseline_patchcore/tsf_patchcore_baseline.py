"""Unregistered baseline (DESIGN.md): anomalib PatchCore, default arm and native-tile arm, on the Protocol 5 TSFabrics
test cohorts. Imports the frozen selection code read-only (kaggle_tsfabrics_rev, p5_tsfabrics_run, p5_core).

Usage on Kaggle: python tsf_patchcore_baseline.py [--limit N] [--out DIR]
Resumable per cluster (a cluster's npz+json are written atomically at the end of the cluster).
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_core as C                       # noqa: E402
import p5_tsfabrics_run as T              # noqa: E402
import kaggle_tsfabrics_rev as K          # noqa: E402

SEED = 13017
N_TRAIN = 300
H, W, SIDE = 640, 800, 256
ARMS = ('A_default', 'A_tiled')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def to_tensor(pil):
    a = np.asarray(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).contiguous()


def make_model(dev):
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    torch.manual_seed(SEED)
    m = PatchcoreModel(layers=['layer2', 'layer3'], backbone='wide_resnet50_2', pre_trained=True, num_neighbors=9)
    return m.to(dev)


def default_transform():
    from anomalib.models import Patchcore
    return Patchcore.configure_pre_processor().transform        # anomalib 2.x default: Resize(256,256) + Normalize


def norm_only():
    from torchvision.transforms.v2 import Normalize
    return Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def fit(model, batches, ratio=0.1):
    model.train()
    with torch.no_grad():
        for b in batches:
            model(b)
    try:
        model.subsample_embedding(sampling_ratio=ratio)
    except TypeError:
        emb = torch.vstack(model.embedding_store)
        model.subsample_embedding(emb, ratio)
    if hasattr(model, 'embedding_store'):
        model.embedding_store = []
    model.eval()
    return int(model.memory_bank.shape[0])


def bank_digest(model):
    return hashlib.sha256(model.memory_bank.detach().float().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def score_default(model, tf, img, dev):
    x = tf(img.unsqueeze(0)).to(dev)
    out = model(x)
    amap = F.interpolate(out.anomaly_map.float(), size=(H, W), mode='bilinear', align_corners=False)[0, 0]
    return amap.cpu().numpy(), float(out.pred_score.reshape(-1)[0])


@torch.no_grad()
def score_tiled(model, tf, img, dev):
    coords = C.grid_layout(H, W, SIDE)
    x = torch.stack([img[:, y:y + SIDE, xx:xx + SIDE] for y, xx in coords])
    out = model(tf(x).to(dev))
    maps = [m[0].float().cpu().numpy() for m in out.anomaly_map]
    field = C.fuse_max(H, W, maps, coords, SIDE)
    return field, float(field.max())


def cluster_run(c, idx, sub, dev, limit, od):
    path = od / f'{c}.npz'
    if path.exists() and path.with_suffix('.json').exists():
        log(c, 'done earlier'); return
    t0 = time.time()
    ref = K.ref_frames(idx, c, 'cluster')
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(ref), min(N_TRAIN, len(ref)), replace=False))
    grid = C.grid_layout(H, W, SIDE)
    tile_pick = [grid[int(rng.integers(len(grid)))] for _ in pick]
    tf_def, tf_tile = default_transform(), norm_only()
    models, info = {}, {}
    for arm in ARMS:
        m = make_model(dev)
        def batches(arm=arm):
            buf = []
            for k, (y, x) in zip(pick, tile_pick):
                s, i = ref[k]
                im = to_tensor(T.rgb(idx[s][1][i]))
                buf.append(tf_def(im.unsqueeze(0))[0] if arm == 'A_default' else tf_tile(im[:, y:y + SIDE, x:x + SIDE]))
                if len(buf) == 16:
                    yield torch.stack(buf).to(dev); buf = []
            if buf:
                yield torch.stack(buf).to(dev)
        tb = time.time()
        n = fit(m, batches())
        models[arm] = m
        info[arm] = {'bank_size': n, 'bank_sha256': bank_digest(m), 'fit_seconds': time.time() - tb}
        log(c, arm, 'bank', n, f'{time.time() - tb:.0f}s')
    info['train_sources'] = [[ref[k][0], str(ref[k][1]), int(y), int(x)]
                             for k, (y, x) in zip(pick, tile_pick)]
    sel = sub[c]
    if limit:
        d = [x for x in sel if x[2] == 'defect'][:limit]
        sel = d + [x for x in sel if x[2] != 'defect'][:limit]
    hists = {a: [] for a in ARMS}
    scores = {a: [] for a in ARMS}
    recs = []
    for s, i, kind in sel:
        im = to_tensor(T.rgb(idx[s][1][i]))
        mask = T.gray_mask(idx[s][2]['defect'][i], (H, W)) if kind == 'defect' else np.zeros((H, W), bool)
        for arm in ARMS:
            fld, sc = (score_default if arm == 'A_default' else score_tiled)(models[arm], tf_def if arm == 'A_default' else tf_tile, im, dev)
            hists[arm].append(C.hist(C.to_bins(fld), mask))
            scores[arm].append(sc)
        recs.append({'id': f'{s}/{i}', 'kind': kind, 'defect_px': int(mask.sum())})
        if len(recs) % 100 == 0:
            log(c, len(recs), 'images', f'{time.time() - t0:.0f}s')
    res = {}
    labels = np.array([r['defect_px'] > 0 for r in recs])
    for arm in ARMS:
        Tm, Pm = C.dense(hists[arm])
        res[arm] = {'pixel_ap': float(C.ap_from_hist(Tm.sum(0), Pm.sum(0))),
                    'image_auroc': C.auroc(scores[arm], labels)}
    arrays = {}
    for arm in ARMS:
        Tm, Pm = C.dense(hists[arm])
        arrays[f'{arm}|tot'] = Tm.sum(0); arrays[f'{arm}|pos'] = Pm.sum(0)
        arrays[f'{arm}|img_score'] = np.array(scores[arm])
    import anomalib
    meta = {'cluster': c, 'stage': od.name, 'design_sha256': hashlib.sha256(
                (Path(__file__).resolve().parent / 'DESIGN.md').read_bytes()).hexdigest(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'anomalib': anomalib.__version__, 'torch': torch.__version__, 'device': dev,
            'gpu': torch.cuda.get_device_name(0) if dev == 'cuda' else None,
            'n_train': int(len(pick)), 'banks': info, 'images': recs, 'results': res,
            'seconds': time.time() - t0}
    tmp = od / f'.{c}.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    tmp.replace(path)
    log(c, 'done', json.dumps(res), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='/kaggle/working/patchcore_baseline')
    ap.add_argument('--clusters', nargs='*', default=None)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    root = T.find_root()
    idx = {s: T.index_scenario(root, s) for s in T.CLUSTERS}
    sub = K.p5_subsets(idx)
    od = Path(a.out) / ('smoke' if a.limit else 'full'); od.mkdir(parents=True, exist_ok=True)
    log('device', dev, 'clusters', T.TEST, 'n_test', {c: len(sub[c]) for c in T.TEST})
    for c in (a.clusters or T.TEST):
        cluster_run(c, idx, sub, dev, a.limit, od)
    log('ALL DONE')
