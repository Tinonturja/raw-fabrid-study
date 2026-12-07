"""OLP extension: data rules, folds, masks and the estimand (NumPy only, no images, no torch).

Design (protocol section 10): front-light RGB only; for each eligible fabric, leave-one-scan-out within the fabric:
the bank for held-out scan s is built from the defect-free front-light images of the other scans of the same fabric,
and every pair of scan s is scored with it. Back-light images are never read.

Estimand. A held-out scan with no defect has no positive pixel, so a per-scan AP is undefined. The primary
estimand is therefore pooled per fabric: every pixel of every scan of the fabric is scored by the bank that excluded
its own scan, the scan histograms are summed, and pixel AP is computed once per fabric and arm. Defect-free scans
enter as negatives only. Each eligible fabric has at least two scans with defects, so every fabric AP is defined.
Contrast per fabric = AP(R2) - AP(R1) with the same banks, averaged over fits. Summary = unweighted mean over fabrics.
Uncertainty = two-stage bootstrap: fabrics with replacement, then scans with replacement within each sampled fabric,
stratified into scans with and without defects (each stratum keeps its size, so every draw has positives), then fits
with replacement. Fabrics are categories of one dataset, not shown to be independent acquisitions; the interval is
conditional on these fabrics and is labelled descriptive.
"""
import hashlib, json, math
from itertools import product
from pathlib import Path

import numpy as np

import rev_core as R

ELIGIBLE = ('Textile_1', 'Textile_2', 'Textile_3', 'Textile_4', 'Textile_5', 'Textile_6', 'Textile_7', 'Textile_8',
            'Textile_9', 'Textile_12', 'Textile_13', 'Textile_14', 'Textile_16', 'Textile_18', 'Textile_21',
            'Textile_23', 'Textile_24', 'Textile_28', 'Textile_29', 'Textile_31', 'Textile_38')   # audit, 1 Dec 2026
OLP_FITS = (23017, 23027, 23037)   # protocol section 10.7 (revised) applied to the Mac and Kaggle timings, 1 Dec 2026
H, W = 2050, 2448
WINDOW = 256
MANIFEST = 'olp_frontlight_manifest.sha256'   # canonical SHA-256 of every front-light PNG of the 21 fabrics (frozen)
BANK_PLATFORM = 'mac'   # protocol 10.7 (revised 1 Dec 2026 evening): every OLP bank is built on the Mac
BOOT_SEED, REPS = 13017, 2000


# ---------------- annotations ----------------

def load_fabric(root, fabric):
    """{scan: [(image_id, faulty, image_index_in_json)]}, annotations by image index, and the raw json."""
    d = json.loads((Path(root) / fabric / 'dataset.json').read_text())
    scans = {}
    for k, im in enumerate(d['images']):
        fl = im['path_fl']
        assert fl.startswith('./'), fl
        iid = fl[2:]                                   # e.g. '2/c_fl0043.png' (relative to the fabric folder)
        scan = iid.split('/')[0]
        faulty = im['target'] != [0]
        assert (iid.split('/')[-1][0] == 'f') == faulty, iid
        assert (im['height'], im['width']) == (H, W), iid
        scans.setdefault(scan, []).append((iid, faulty, im['id']))
    ann = {}
    for a in d['annotations']:
        ann.setdefault(a['image_id'], []).append(a)
    return {s: sorted(v) for s, v in sorted(scans.items())}, ann, d


def eligible_fabrics(root, names):
    """Fabrics with at least two scans and at least two scans containing a faulty pair."""
    out = []
    for f in names:
        scans, _, _ = load_fabric(root, f)
        if len(scans) >= 2 and sum(any(x[1] for x in v) for v in scans.values()) >= 2:
            out.append(f)
    return out


def rle_counts(s):
    """COCO compressed RLE string to run lengths."""
    cnts, p, m = [], 0, 0
    while p < len(s):
        x, k, more = 0, 0, 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1f) << 5 * k
            more = c & 0x20
            p += 1; k += 1
            if not more and (c & 0x10):
                x |= -1 << 5 * k
        if m > 2:
            x += cnts[m - 2]
        cnts.append(x); m += 1
    return cnts


def rle_mask(seg):
    h, w = seg['size']
    c = seg['counts']
    cnts = rle_counts(c) if isinstance(c, str) else list(c)
    flat = np.zeros(h * w, bool)
    pos, val = 0, False
    for n in cnts:
        if val:
            flat[pos:pos + n] = True
        pos += n; val = not val
    return flat.reshape(w, h).T


def image_mask(ann, json_id):
    m = np.zeros((H, W), bool)
    for a in ann.get(json_id, []):
        mk = rle_mask(a['segmentation'])
        assert mk.shape == (H, W)
        m |= mk
    return m


# ---------------- folds and inventory ----------------

def folds(scans):
    """{held-out scan: (test items, bank source ids)}: sources = defect-free images of all other scans."""
    out = {}
    for s, items in scans.items():
        src = sorted(i for t, v in scans.items() if t != s for i, faulty, _ in v if not faulty)
        out[s] = (items, src)
    return out


def arms(nfits=None):
    nfits = len(OLP_FITS) if nfits is None else nfits
    return sorted(f'{sn}|{lay}|f{i}' for sn in ('patchcore', 'gauss') for lay in ('R1', 'R2') for i in range(nfits))


def inventory(root, fabrics=ELIGIBLE):
    """{file stem: arm list}; one file per held-out scan."""
    inv = {}
    for f in fabrics:
        scans, _, _ = load_fabric(root, f)
        for s in scans:
            inv[f'{f}__{s}'] = arms()
    return inv


def bank_plan(n_sources):
    """1,000 windows of 256 x 256 from the edge-aligned grid of the source images, 128 WRN-50 positions each."""
    per_image = len(R.grid(H, W, WINDOW, WINDOW))
    return R.candidate_plan(n_sources * per_image, R.wrn_positions(WINDOW, WINDOW))


# ---------------- estimand ----------------

def dense_sum(npz, arm, n_bins):
    """Sum of the per-image sparse histograms of one arm -> dense (tot, pos)."""
    b, t, p = npz[f'{arm}|bins'], npz[f'{arm}|tot'], npz[f'{arm}|pos']
    T = np.bincount(b, weights=t, minlength=n_bins)
    P = np.bincount(b, weights=p, minlength=n_bins)
    return T, P


def fabric_contrast(scan_hists, x_arm, y_arm, nfits, scan_idx=None, fit_idx=None):
    """scan_hists: {arm: (T[scans, bins], P[scans, bins])}. Mean over fits of AP(x) - AP(y), each AP pooled over
    the selected scans (indices may repeat, as in a bootstrap draw)."""
    fit_idx = range(nfits) if fit_idx is None else fit_idx
    vals = []
    for i in fit_idx:
        ap = []
        for arm in (f'{x_arm}|f{i}', f'{y_arm}|f{i}'):
            T, P = scan_hists[arm]
            if scan_idx is not None:
                T, P = T[scan_idx], P[scan_idx]
            ap.append(R.ap_from_hist(T.sum(0), P.sum(0))[0])
        vals.append(ap[0] - ap[1])
    return float(np.mean(vals))


def two_stage_boot(fabrics, has_defect, x_arm, y_arm, nfits, reps=REPS, seed=BOOT_SEED):
    """fabrics: {name: scan_hists}; has_defect: {name: bool array per scan}. Stratified scan resampling."""
    rng = np.random.default_rng(seed)
    names = sorted(fabrics)
    out = np.empty(reps)
    for b in range(reps):
        vals = []
        for f in rng.choice(names, len(names), replace=True):
            hd = has_defect[f]
            pos, neg = np.flatnonzero(hd), np.flatnonzero(~hd)
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg)) if len(neg) else
                                  np.array([], int)])
            fits = rng.integers(0, nfits, nfits)
            vals.append(fabric_contrast(fabrics[f], x_arm, y_arm, nfits, idx, fits))
        out[b] = np.mean(vals)
    return out


def signflip_exact(d, chunk=1 << 16):
    """Exact two-sided sign-flip p for up to about 24 values, enumerated in chunks."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean()) - 1e-15
    if n <= 12:
        return R.signflip_p(d)
    hits, total = 0, 1 << n
    bits = np.arange(n)
    for s in range(0, total, chunk):
        k = np.arange(s, min(s + chunk, total))[:, None]
        signs = 1 - 2 * ((k >> bits) & 1)
        hits += int((np.abs((signs * d).mean(1)) >= obs).sum())
    return hits / total


def summarise(fabrics, has_defect, x_arm, y_arm, nfits, label=''):
    per = {f: fabric_contrast(h, x_arm, y_arm, nfits) for f, h in sorted(fabrics.items())}
    v = np.array(list(per.values()))
    res = {'estimand': 'unweighted mean over fabrics of the fit-averaged contrast of fabric-pooled pixel AP '
                       '(each scan scored by its leave-one-scan-out bank)',
           'estimate': float(v.mean()), 'per_fabric': per, 'fabrics_negative': int((v < 0).sum()),
           'n_fabrics': len(v),
           'ci95_two_stage_fabrics_then_stratified_scans_then_fits':
               R.ci(two_stage_boot(fabrics, has_defect, x_arm, y_arm, nfits)),
           'signflip_p_across_fabrics_descriptive': signflip_exact(v),
           'leave_one_fabric_out': R.leave_one_out(per),
           'note': 'fabrics are categories of one dataset; not shown to be independent acquisitions'}
    c = res['ci95_two_stage_fabrics_then_stratified_scans_then_fits']
    print(f'{label:44s} {res["estimate"]:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}] {res["fabrics_negative"]}/{len(v)} neg')
    return res


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


# ---------------- hardware allocation (protocol section 10.7) ----------------

def fold_source_loads(root, fabric, fits):
    """{held-out scan: distinct source images loaded per bank, summed over the fits}, from the fold seeds alone."""
    scans, _, _ = load_fabric(root, fabric)
    out = {}
    for s, (items, src) in folds(scans).items():
        allw = [(iid, y, x) for iid in src for y, x in R.grid(H, W, WINDOW, WINDOW)]
        n, _ = R.candidate_plan(len(allw), R.wrn_positions(WINDOW, WINDOW))
        tot = 0
        for base in fits:
            rng, _ = R.streams(base, f'olp|{fabric}|{s}')
            pick = rng['select'].choice(len(allw), n, replace=False)
            tot += len({allw[i][0] for i in pick})
        out[s] = tot
    return out


def fabric_hours(root, fabric, fits, p):
    """Projected hours for one fabric on one platform. p: bank_s (per bank, measured with 15 source images),
    load_s (per further source-image load), image_s (per scored pair with len(fits) banks)."""
    scans, _, _ = load_fabric(root, fabric)
    loads = fold_source_loads(root, fabric, fits)
    n_img = sum(len(v) for v in scans.values())
    bank = sum(len(fits) * p['bank_s'] + max(0, loads[s] - 15 * len(fits)) * p['load_s'] for s in scans)
    return (bank + n_img * p['image_s']) / 3600


def bank_hours(root, fabric, fits, p):
    """Projected hours to build (not score) every bank of one fabric on one platform; p as in fabric_hours."""
    scans, _, _ = load_fabric(root, fabric)
    loads = fold_source_loads(root, fabric, fits)
    return sum(len(fits) * p['bank_s'] + max(0, loads[s] - 15 * len(fits)) * p['load_s'] for s in scans) / 3600


def allocate(hours, caps, session_cap=None, cost=None):
    """Deterministic longest-first assignment of whole fabrics to platforms.
    hours: {platform: {fabric: h}}, the hours a fabric occupies the platform that scores it (also the session check);
    caps: {platform: h}; session_cap: {platform: max h for one fabric}.
    cost (optional): {platform: {fabric: {platform: h}}}, the hours that scoring the fabric on a platform adds to every
    platform (used when banks are built on one platform and scored on another). Without cost, each fabric goes to the
    platform whose load-to-capacity ratio after adding it is lowest; with cost, to the choice whose largest
    load-to-capacity ratio over all platforms is lowest (ties: alphabetical). Returns (assignment, loads, feasible)."""
    plats = sorted(caps)
    loads = {q: 0.0 for q in plats}
    assign = {}
    if cost is None:
        cost = {q: {f: {q: hours[q][f]} for f in hours[q]} for q in plats}
        key = lambda q, f: ((loads[q] + hours[q][f]) / caps[q], q)
    else:
        key = lambda q, f: (max((loads[r] + cost[q][f].get(r, 0.0)) / caps[r] for r in plats), q)
    order = sorted(hours[plats[0]], key=lambda f: (-max(hours[q][f] for q in plats), f))
    for f in order:
        ok = [q for q in plats if session_cap is None or q not in session_cap or hours[q][f] <= session_cap[q]]
        q = min(ok, key=lambda q: key(q, f))
        assign[f] = q
        for r, h in cost[q][f].items():
            loads[r] += h
    return assign, loads, all(loads[q] <= caps[q] for q in plats)
