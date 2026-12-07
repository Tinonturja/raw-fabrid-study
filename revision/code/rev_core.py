"""Revision R: NumPy-only helpers (layouts with rectangular windows, candidate budgets, seed streams,
resampling designs). Testable without PyTorch. Protocol: protocol/REVISION_PROTOCOL.md."""
import hashlib, math
from itertools import product
import numpy as np

BASE_SEEDS = (23017, 23027, 23037, 23047, 23057)     # five fresh bank fits (Q1)
TOTAL_CANDIDATES = 128000
BANK_SIZE = 10240
MIN_WINDOWS = 1000
BOOT_SEED, REPS = 13017, 2000


# ---------- seed streams ----------

STAGES = ("select", "sample", "coreset", "final")


def streams(base, unit):
    """Independent, named RNG streams for one bank fit: SeedSequence(base) with a unit-specific spawn key.
    select: which source windows / tiles; sample: which positions in each window; coreset: projection and start;
    final: random subsample. Changing `base` changes every stage; the unit key keeps units independent."""
    key = int(hashlib.sha256(str(unit).encode()).hexdigest()[:8], 16)
    ss = np.random.SeedSequence(entropy=base, spawn_key=(key,))
    kids = ss.spawn(len(STAGES))
    return {name: np.random.default_rng(k) for name, k in zip(STAGES, kids)}, \
        {name: int(k.generate_state(1)[0]) for name, k in zip(STAGES, kids)}


# ---------- rectangular edge-aligned layouts ----------

def positions(length, side):
    assert length >= side, (length, side)
    p = list(range(0, length - side + 1, side))
    if p[-1] + side < length:
        p.append(length - side)
    return p


def grid(h, w, wh, ww):
    return [(y, x) for y in positions(h, wh) for x in positions(w, ww)]


def coverage(h, w, coords, wh, ww):
    m = np.zeros((h, w), np.int32)
    for y, x in coords:
        m[y:y + wh, x:x + ww] += 1
    return m


def fuse_max(h, w, maps, coords, wh, ww):
    f = np.full((h, w), -np.inf, np.float32)
    for m, (y, x) in zip(maps, coords):
        assert m.shape == (wh, ww), (m.shape, wh, ww)
        np.maximum(f[y:y + wh, x:x + ww], m, out=f[y:y + wh, x:x + ww])
    return f


# ---------- candidate budget ----------

def candidate_plan(n_available, valid_per_window, total=TOTAL_CANDIDATES, min_windows=MIN_WINDOWS):
    """Choose the number of windows n and vectors per window k so that n * k >= total and k <= valid_per_window.
    n = min(available, max(min_windows, ceil(total / valid_per_window))): at least 1,000 windows when that many
    exist (as in Protocol 5), more when a window holds too few valid positions, all of them when fewer exist
    (AITEX: 60 strips). Refuses if the available windows cannot supply the total."""
    n = min(n_available, max(min_windows, math.ceil(total / valid_per_window)))
    if n * valid_per_window < total:
        raise ValueError(f"{n_available} windows x {valid_per_window} valid positions cannot supply {total} candidates")
    k = math.ceil(total / n)
    assert k <= valid_per_window and n * k >= total
    return n, k


def dino_valid_per_window(h, w, patch=14):
    """Tokens whose 14 x 14 patch lies wholly inside an h x w input (the Protocol 5 bank validity rule)."""
    return (h // patch) * (w // patch)


def wrn_positions(h, w):
    """WRN-50 layer-2 lattice (stride 8)."""
    return math.ceil(h / 8) * math.ceil(w / 8)


# ---------- AP ----------

def ap_from_hist(tot, pos):
    tot = np.atleast_2d(tot)[:, ::-1]; pos = np.atleast_2d(pos)[:, ::-1]
    ct = np.cumsum(tot, 1); cp = np.cumsum(pos, 1); npos = cp[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(ct > 0, cp / np.maximum(ct, 1), 0.0)
        ap = (pos * prec).sum(1) / npos
    ap[npos == 0] = np.nan
    return ap


# ---------- resampling designs ----------

def signflip_p(d):
    d = np.asarray(d, float); obs = abs(d.mean())
    f = np.array(list(product([1, -1], repeat=len(d))))
    return float((np.abs((f * d).mean(1)) >= obs - 1e-15).mean())


def nested_unit_rep_boot(M, reps=REPS, seed=BOOT_SEED):
    """M: (units, fits) contrast per unit and bank fit, banks fitted separately per unit (RAW-FABRID folds).
    Stage 1 resamples units; stage 2 resamples fits within each sampled unit; statistic = mean over units of the
    within-unit mean. Fits are nested in units because each unit's banks are built for that unit only."""
    M = np.asarray(M, float); U, R = M.shape
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for b in range(reps):
        u = rng.integers(0, U, U)
        r = rng.integers(0, R, (U, R))
        out[b] = M[u[:, None], r].mean()
    return out


def unit_boot(x, reps=REPS, seed=BOOT_SEED):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    return x[rng.integers(0, len(x), (reps, len(x)))].mean(1)


def whole_study_fit_boot(T_by_fit, P_by_fit, Ta_by_fit=None, Pa_by_fit=None, reps=REPS, seed=BOOT_SEED):
    """Pooled-AP designs with one bank for the whole cohort (AITEX). T_by_fit, P_by_fit: (fits, images, bins) for
    arm x; Ta/Pa for arm y (contrast x - y). Each draw resamples images (shared across arms) and picks ONE bank fit
    for all images of that draw; pooled AP is recomputed from the weighted summed histograms. Never mixes fits
    across strips and never averages per-strip AP."""
    T = np.asarray(T_by_fit, float); P = np.asarray(P_by_fit, float)
    F, N, _ = T.shape
    rng_img = np.random.default_rng(seed)             # image draws: identical whatever the number of fits
    rng_fit = np.random.default_rng([seed, 1])        # fit draws: separate stream
    out = np.empty(reps)
    for b in range(reps):
        c = np.bincount(rng_img.integers(0, N, N), minlength=N).astype(float)
        f = rng_fit.integers(0, F)
        a = ap_from_hist(c @ T[f], c @ P[f])[0]
        if Ta_by_fit is not None:
            a -= ap_from_hist(c @ np.asarray(Ta_by_fit, float)[f], c @ np.asarray(Pa_by_fit, float)[f])[0]
        out[b] = a
    return out


def ci(x, level=0.95):
    x = np.asarray(x); x = x[np.isfinite(x)]; a = (1 - level) / 2
    return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def leave_one_out(per_unit):
    k = list(per_unit); x = np.array([per_unit[u] for u in k], float)
    return {u: float(np.delete(x, i).mean()) for i, u in enumerate(k)}


def whole_study_avg_boot(T_by_fit, P_by_fit, Ta_by_fit, Pa_by_fit, reps=REPS, seed=BOOT_SEED):
    """AITEX primary estimand for Q1: the contrast AVERAGED over bank fits, each fit applied to the whole cohort.
    Each draw resamples strips (shared by every fit and both arms) and resamples the fits with replacement; the
    statistic is the mean over the drawn fits of [pooled AP_f(x) - pooled AP_f(y)], each recomputed from that fit's
    weighted summed histograms. Fits are never mixed across strips; per-strip AP is never averaged."""
    T, P = np.asarray(T_by_fit, float), np.asarray(P_by_fit, float)
    Ta, Pa = np.asarray(Ta_by_fit, float), np.asarray(Pa_by_fit, float)
    F, N, _ = T.shape
    rng_img = np.random.default_rng(seed)
    rng_fit = np.random.default_rng([seed, 2])
    out = np.empty(reps)
    for b in range(reps):
        c = np.bincount(rng_img.integers(0, N, N), minlength=N).astype(float)
        fs = rng_fit.integers(0, F, F)
        per = {f: ap_from_hist(c @ T[f], c @ P[f])[0] - ap_from_hist(c @ Ta[f], c @ Pa[f])[0] for f in set(fs.tolist())}
        out[b] = np.mean([per[f] for f in fs])
    return out


# ---------- expected output inventory (the analysis refuses to compare incomplete sets) ----------

RF_ROLLS = [f'Rollo{i}A' for i in range(1, 8)]
TSF_CLUSTERS = ['C1', 'C2', 'C4', 'C5', 'C6', 'C7', 'C9']
TSF_GROUP_REGIME = ['C1', 'C4', 'C5', 'C6', 'C7']          # clusters whose condition group holds other clusters
E2_SEEDS = (13017, 13027, 13037)


def q1_arms(nfits=len(BASE_SEEDS)):
    return sorted(f'{sn}|{lay}|f{i}' for sn in ('patchcore', 'gauss') for lay in ('R1', 'R2') for i in range(nfits))


def e2_arms():
    return sorted(f'{f}_{b}_{l}_s{s}' for f in 'DW' for b in ('Btile', 'Bfull') for l in ('R2', 'R1') for s in E2_SEEDS)


def q3_arms():
    return sorted(f'dino|{lay}|{k}_{sel}_s{s}' for lay in ('R1', 'R2') for k in ('Btile', 'Bfull')
                  for sel in ('rand', 'greedy') for s in E2_SEEDS)


Q4_FITS = (23017, 23027, 23037)   # protocol section 6 applied to the timing report: 3 fits
Q4_SIZES = {'rawfabrid': [(128, 128), (256, 256), (512, 512)], 'aitex': [(256, 128), (256, 256), (256, 512)]}


def q4_arms(sn, sizes, nfits):
    arms = []
    for fi in range(nfits):
        for wh, ww in sizes:
            t = f'{wh}x{ww}'
            arms += [f'{sn}|R2_{t}|B{t}_f{fi}', f'{sn}|R1|B{t}_f{fi}', f'{sn}|R2_{t}|B256x256_f{fi}']
        arms.append(f'{sn}|R1|Bfull_f{fi}')
    return sorted(set(arms))


def inventory(question, q4_fits=None):
    """{file stem: expected arm list} for a complete experiment (Mac outputs; Kaggle parts listed separately)."""
    q4_fits = len(Q4_FITS) if q4_fits is None else q4_fits
    if question == 'q1':
        inv = {f'rawfabrid__{u}': q1_arms() for u in RF_ROLLS}
        inv['aitex__aitex'] = q1_arms()
    elif question == 'q2':
        inv = {'aitex__aitex': e2_arms()}
    elif question == 'q3':
        inv = {f'rawfabrid__{u}': q3_arms() for u in RF_ROLLS}
    elif question == 'q4':
        inv = {}
        for fam, sn in (('wrn50', 'patchcore'), ('dino', 'dino')):
            for u in RF_ROLLS:
                inv[f'rawfabrid__{u}__{fam}'] = q4_arms(sn, Q4_SIZES['rawfabrid'], q4_fits)
            inv[f'aitex__aitex__{fam}'] = q4_arms(sn, Q4_SIZES['aitex'], q4_fits)
    elif question == 'tsf_C':
        inv = {c: q1_arms() for c in TSF_CLUSTERS}
    elif question == 'tsf_B':
        inv = {f'{c}__cluster': e2_arms() for c in TSF_CLUSTERS}
        inv.update({f'{c}__group': e2_arms() for c in TSF_GROUP_REGIME})
    else:
        raise ValueError(question)
    return inv
