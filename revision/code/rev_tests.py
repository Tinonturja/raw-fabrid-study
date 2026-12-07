"""Tests for the revision code. NumPy tests run anywhere; torch tests run where PyTorch and the weights exist.
Usage: python code/rev_tests.py [--torch]"""
import json, math, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_core as R  # noqa: E402

FAILS = []


def check(name, cond, detail=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail and not cond else ''))
    if not cond:
        FAILS.append(name)


def brute_ap(scores, labels):
    """AP with tied scores ranked together (the histogram convention)."""
    order = np.argsort(-scores, kind='stable')
    s, l = scores[order], labels[order]
    ap, tp, seen, i = 0.0, 0, 0, 0
    P = l.sum()
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        tp += l[i:j].sum(); seen += j - i
        ap += l[i:j].sum() * tp / seen
        i = j
    return ap / P


def numpy_tests():
    # layouts: complete coverage, in bounds, for every geometry used
    geos = [(1024, 1792, 128, 128), (1024, 1792, 256, 256), (1024, 1792, 512, 512),
            (256, 4096, 256, 128), (256, 4096, 256, 256), (256, 4096, 256, 512), (640, 800, 256, 256)]
    for h, w, wh, ww in geos:
        g = R.grid(h, w, wh, ww)
        cov = R.coverage(h, w, g, wh, ww)
        inb = all(0 <= y and y + wh <= h and 0 <= x and x + ww <= w for y, x in g)
        check(f'layout complete {h}x{w} / {wh}x{ww} ({len(g)} windows)', cov.min() >= 1 and inb)
    check('RAW-FABRID 512 grid has overlapping last column', R.coverage(1024, 1792, R.grid(1024, 1792, 512, 512), 512, 512).max() == 2)
    check('RAW-FABRID 128/256 grids are exact', R.coverage(1024, 1792, R.grid(1024, 1792, 128, 128), 128, 128).max() == 1)
    # max fusion: one value per unique pixel, equal to the max over windows
    rng = np.random.default_rng(0)
    g = R.grid(640, 800, 256, 256)
    maps = [rng.random((256, 256)).astype(np.float32) for _ in g]
    f = R.fuse_max(640, 800, maps, g, 256, 256)
    y, x = 300, 600
    want = max(m[y - gy, x - gx] for m, (gy, gx) in zip(maps, g) if gy <= y < gy + 256 and gx <= x < gx + 256)
    check('fuse_max takes the maximum over overlapping windows', f[y, x] == want and np.isfinite(f).all())
    # candidate budgets for every size and family (RAW-FABRID pools are large; AITEX has 60 strips)
    plans = {}
    for name, (wh, ww), avail in [('rf128', (128, 128), 400 * 112), ('rf256', (256, 256), 400 * 28),
                                  ('rf512', (512, 512), 400 * 8), ('ai128', (256, 128), 60 * 32),
                                  ('ai256', (256, 256), 60 * 16), ('ai512', (256, 512), 60 * 8)]:
        for fam, valid in (('wrn', R.wrn_positions(wh, ww)), ('dino', R.dino_valid_per_window(wh, ww))):
            n, k = R.candidate_plan(avail, valid)
            plans[f'{name}_{fam}'] = (n, k, valid)
            check(f'candidate budget {name} {fam}: {n} windows x {k} >= 128000, k <= {valid}',
                  n * k >= R.TOTAL_CANDIDATES and k <= valid and n <= avail)
    check('DINOv2 128-px windows need more windows (81 valid tokens)', plans['rf128_dino'][0] == 1581)
    check('AITEX 256x256 WRN plan equals Protocol 5 (960 tiles x 134)', plans['ai256_wrn'][:2] == (960, 134))
    try:
        R.candidate_plan(10, 100)
        check('candidate_plan refuses an impossible budget', False)
    except ValueError:
        check('candidate_plan refuses an impossible budget', True)
    # seed streams: reproducible, distinct per base, per unit and per stage
    a, sa = R.streams(23017, 'q1|rawfabrid|Rollo1A')
    b, sb = R.streams(23017, 'q1|rawfabrid|Rollo1A')
    c, sc = R.streams(23027, 'q1|rawfabrid|Rollo1A')
    d, sd = R.streams(23017, 'q1|rawfabrid|Rollo2A')
    check('seed streams reproducible', sa == sb and a['select'].integers(1 << 30) == b['select'].integers(1 << 30))
    check('seed streams differ by base and by unit', sa != sc and sa != sd)
    check('stages are distinct streams', len(set(sa.values())) == len(sa))
    # AP from histograms equals tie-aware brute-force AP
    s = np.round(rng.random(5000), 2); l = rng.random(5000) < 0.05
    bins = np.rint(s * 100).astype(int)
    tot = np.bincount(bins, minlength=101); pos = np.bincount(bins[l], minlength=101)
    check('histogram AP equals tie-aware AP', abs(R.ap_from_hist(tot, pos)[0] - brute_ap(s, l)) < 1e-12)
    # nested bootstrap: zero width without variation; width grows with fit variation
    M0 = np.full((7, 5), -0.02)
    bz = R.nested_unit_rep_boot(M0, reps=200)
    check('nested bootstrap degenerate without variation', np.allclose(bz, -0.02))
    Mu = np.tile(rng.normal(-0.02, 0.01, (7, 1)), (1, 5))
    Mf = Mu + rng.normal(0, 0.01, (7, 5))
    w_u = np.subtract(*R.ci(R.nested_unit_rep_boot(Mu, reps=1000))[::-1])
    w_f = np.subtract(*R.ci(R.nested_unit_rep_boot(Mf, reps=1000))[::-1])
    check('nested bootstrap widens when fits vary', w_f > w_u)
    # whole-study fit bootstrap: identical fits reduce to the image bootstrap with one fit
    T = rng.integers(1, 50, (1, 30, 40)).astype(float); P = np.minimum(T, rng.integers(0, 3, (1, 30, 40)))
    one = R.whole_study_fit_boot(T, P, reps=300, seed=5)
    three = R.whole_study_fit_boot(np.repeat(T, 3, 0), np.repeat(P, 3, 0), reps=300, seed=5)
    check('whole-study bootstrap with identical fits equals one-fit bootstrap',
          np.allclose(np.sort(one), np.sort(three)))
    pooled = R.ap_from_hist(T[0].sum(0), P[0].sum(0))[0]
    check('pooled AP is computed from summed histograms, not mean per-image AP',
          abs(pooled - np.nanmean(R.ap_from_hist(T[0], P[0]))) > 1e-6)
    check('exhaustive sign-flip minimum p with 4 units is 0.125', R.signflip_p([-1, -2, -3, -4]) == 0.125)

    # fit-averaged whole-study bootstrap (AITEX primary): identical fits reduce to the image-only bootstrap
    Ta = T + 1; Pa = P
    one = R.whole_study_avg_boot(T, P, Ta, Pa, reps=200, seed=5)
    five = R.whole_study_avg_boot(np.repeat(T, 5, 0), np.repeat(P, 5, 0), np.repeat(Ta, 5, 0), np.repeat(Pa, 5, 0),
                                  reps=200, seed=5)
    check('fit-averaged bootstrap with identical fits equals the image bootstrap', np.allclose(one, five))
    T2 = np.concatenate([T, T * 0 + 1]); P2 = np.concatenate([P, P]); P2 = np.minimum(P2, T2)
    b = R.whole_study_avg_boot(T2, P2, np.concatenate([Ta, Ta]), np.concatenate([Pa, Pa]), reps=300, seed=5)
    check('fit-averaged bootstrap varies when fits differ', np.std(b) > 0)
    # inventory: complete experiment sizes
    inv = {q: len(R.inventory(q)) for q in ('q1', 'q2', 'q3', 'q4', 'tsf_C', 'tsf_B')}
    check(f'inventory sizes {inv}', inv == {'q1': 8, 'q2': 1, 'q3': 7, 'q4': 16, 'tsf_C': 7, 'tsf_B': 12})
    check('Q4 uses three fits (section 6)', R.Q4_FITS == (23017, 23027, 23037))
    q4a = R.inventory('q4')
    check('Q4 inventory has arms for three fits in every file',
          all(sorted({x.rsplit('_f', 1)[1] for x in v}) == ['0', '1', '2'] for v in q4a.values()), str(list(q4a.values())[0][:3]))
    check('E2 and Q3 arm sets have 24 arms; Q1 20', len(R.e2_arms()) == 24 and len(R.q3_arms()) == 24 and len(R.q1_arms()) == 20)


def torch_tests():
    import torch
    import rev_run as RR
    import p5_models as M
    dev = RR.device()
    # coreset wrapper reproduces the frozen Protocol 5 coreset at the Protocol 5 seed
    X = torch.randn(3000, 64).half()
    check('coreset wrapper equals Protocol 5 greedy_coreset at seed 13017',
          torch.equal(RR.coreset(X, 200, 13017), M.greedy_coreset(X, 200, 'cpu', log=lambda *a: None)))
    check('coreset changes with the seed', not torch.equal(RR.coreset(X, 200, 13017), RR.coreset(X, 200, 23017)))
    from PIL import Image
    fams = RR.make_fams(['wrn', 'dino'], dev)
    # DINOv2 alignment at every window geometry: a bright square peaks within one token and the map is full size
    for (h, w) in [(128, 128), (512, 512), (256, 128), (256, 512), (257, 263)]:
        a = np.full((h, w, 3), 128, np.uint8)
        a += (np.random.default_rng(1).integers(0, 6, a.shape)).astype(np.uint8)
        y0, x0 = h // 2, w // 3
        a[y0:y0 + 12, x0:x0 + 12] = 255
        im = Image.fromarray(a)
        fam = fams['dino']
        f = RR.feats(fam, [Image.fromarray(np.full((h, w, 3), 128, np.uint8))])
        bank = f.reshape(-1, f.shape[-1])[:200].float().cpu()
        fld = RR.layout_fields(fam, {'b': {'dino': M.DinoKNN(bank, dev)}}, im, None, None)[('b', 'dino')]
        py, px = np.unravel_index(np.argmax(fld), fld.shape)
        ok = fld.shape == (h, w) and abs(py - (y0 + 6)) <= 14 and abs(px - (x0 + 6)) <= 14
        check(f'DINOv2 alignment {h}x{w}: peak at ({py},{px}) near ({y0 + 6},{x0 + 6})', ok)
    # tiled fields at every geometry are full size and finite, for both families
    rng = np.random.default_rng(2)
    for fk, fam in fams.items():
        for (H, W, wh, ww) in [(1024, 1792, 128, 128), (1024, 1792, 512, 512), (256, 4096, 256, 128),
                               (256, 4096, 256, 512)]:
            im = Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
            f = RR.feats(fam, [im.crop((0, 0, ww, wh))])
            bank = f.reshape(-1, f.shape[-1])[:100].float().cpu()
            sc = {'b': RR.scorers_for(fam, bank, None, None, 0, dev, False)}
            fl = RR.layout_fields(fam, sc, im, wh, ww)
            v = list(fl.values())[0]
            check(f'{fk} tiled field {H}x{W} / {wh}x{ww} complete', v.shape == (H, W) and np.isfinite(v).all())
    # window sampling honours the budget and valid positions; same seed -> same candidates
    im = Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))
    wins = [('a', y, x, 128, 128) for y in (0, 128, 256) for x in (0, 128)]
    for fk, fam in fams.items():
        valid = R.dino_valid_per_window(128, 128) if fk == 'dino' else R.wrn_positions(128, 128)
        X1, rec = RR.sample_windows(fam, lambda k: im, wins, min(valid, 50), np.random.default_rng(3))
        X2, _ = RR.sample_windows(fam, lambda k: im, wins, min(valid, 50), np.random.default_rng(3))
        check(f'{fk} window sampling count and reproducibility', len(X1) == 6 * min(valid, 50) and torch.equal(X1, X2))
        try:
            RR.sample_windows(fam, lambda k: im, wins, valid + 1, np.random.default_rng(3))
            check(f'{fk} sampling refuses more positions than valid', False)
        except ValueError:
            check(f'{fk} sampling refuses more positions than valid', True)
    # partial outputs are discarded; a missing arm stops the run
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'u.npz'
        (Path(d) / 'u.tmp.npz').write_text('x'); p.with_suffix('.json').write_text('{}')
        check('incomplete unit is not treated as done', RR.unit_done(p, {'arms': []}, {}) is False
              and not (Path(d) / 'u.tmp.npz').exists())
        try:
            RR.save_unit(Path(d) / 'v.npz', [{'a': (np.array([1], np.int32), np.array([4]), np.array([1]))}], ['a', 'b'], {})
            check('missing arm stops the run', False)
        except SystemExit:
            check('missing arm stops the run', True)
    # RAW-FABRID eligibility: no source frame from the held-out roll, every frame in the eligible set
    rf = RR.RawFabrid()
    for u in rf.units():
        srcs = rf.source_frames(u)
        pool = rf.tile_pool(u)
        ok = all(rf.src[f]['roll'] != u for f in srcs) and all(not t.startswith(u + '_') for t in pool)
        test_ids = set(rf.man['rolls'][u]['frames'])
        check(f'{u}: sources exclude the held-out roll and its evaluation frames', ok and not (set(srcs) & test_ids))

    # Q3 preflight from the manifest alone: E2 windows per roll, never more requested than exist
    man = json.loads((RR.STUDY / 'manifests' / 'rawfabrid_manifest.json').read_text())
    counts = {u: len(RR.q3_candidates(man, u)[1]) for u in sorted(man['rolls'])}
    check(f'Q3 window counts per roll {counts}', counts == {'Rollo1A': 208, 'Rollo2A': 198, 'Rollo3A': 178,
                                                            'Rollo4A': 207, 'Rollo5A': 188, 'Rollo6A': 222, 'Rollo7A': 241})
    pre = RR.q3_preflight(man, rf.src)
    check('Q3 preflight passes and pools are 56,960-77,120 vectors',
          all(56960 <= v['candidates_per_bank'] <= 77120 for v in pre.values()))
    old = RR.Q3_PER
    RR.Q3_PER = 10                    # 178 x 10 < 10,240: the preflight must refuse
    try:
        RR.q3_preflight(man, rf.src); check('Q3 preflight refuses an infeasible budget', False)
    except SystemExit:
        check('Q3 preflight refuses an infeasible budget', True)
    RR.Q3_PER = old
    # resume validation: a complete unit is accepted only for the same experiment and identities
    prov = {'code_sha256': {'a': '1'}, 'weights_sha256': {'w': '2'}, 'dino_repo': 'r', 'protocol_sha256': 'p'}
    expect = {'question': 'Q1', 'unit': 'u', 'seeds': [1, 2], 'arms': ['a']}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'u.npz'
        h = [{'a': (np.array([1], np.int32), np.array([4]), np.array([1]))}]
        RR.save_unit(p, h, ['a'], {'expected': expect, 'provenance': prov, 'images': [{'id': 0}]})
        check('matching complete unit is resumed', RR.unit_done(p, expect, prov) is True)
        for name, e2, p2 in [('different seeds', dict(expect, seeds=[1, 3]), prov),
                             ('different arms', dict(expect, arms=['a', 'b']), prov),
                             ('different code', expect, dict(prov, code_sha256={'a': 'X'})),
                             ('different protocol', expect, dict(prov, protocol_sha256='q'))]:
            try:
                RR.unit_done(p, e2, p2); check(f'resume refuses {name}', False)
            except SystemExit:
                check(f'resume refuses {name}', True)
    # code edited on disk after the process started: full outputs refused, timing outputs flagged
    saved = dict(RR.CODE_AT_START)
    RR.CODE_AT_START['rev_run.py'] = 'edited-elsewhere'
    try:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'v.npz'
            h = [{'a': (np.array([1], np.int32), np.array([4]), np.array([1]))}]
            try:
                RR.save_unit(p, h, ['a'], {'stage': 'full', 'provenance': prov, 'images': [{'id': 0}]})
                check('save refuses a full output when code changed during the run', False)
            except SystemExit:
                check('save refuses a full output when code changed during the run', not p.exists())
            RR.save_unit(p, h, ['a'], {'stage': 'timing', 'provenance': prov, 'images': [{'id': 0}]})
            m = json.loads(p.with_suffix('.json').read_text())
            check('timing output records the changed code files',
                  m['provenance']['code_changed_since_start'] == ['rev_run.py'])
    finally:
        RR.CODE_AT_START.clear(); RR.CODE_AT_START.update(saved)


# ---------------- output validation (analyzer) ----------------

def _write_unit(d, stem, arms, meta, n_img, corrupt=False):
    """Write a unit exactly as rev_run.save_unit does (npz, json with npz_sha256, .done)."""
    import rev_validate as V
    arrays = {}
    for a in arms:
        arrays[f'{a}|bins'] = np.arange(n_img, dtype=np.int32)
        arrays[f'{a}|tot'] = np.full(n_img, 5, np.int64)
        arrays[f'{a}|pos'] = np.ones(n_img, np.int64)
        arrays[f'{a}|off'] = np.arange(n_img + 1, dtype=np.int64)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f'{stem}.npz'
    np.savez_compressed(p, **arrays)
    meta = dict(meta, arms=list(arms), npz_sha256=V.fsha(p))
    (d / f'{stem}.json').write_text(json.dumps(meta))
    (d / f'{stem}.done').write_text(meta['npz_sha256'])
    if corrupt:
        b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 0xFF; p.write_bytes(bytes(b))
    return p


def validator_tests():
    import rev_validate as V
    arms = ['patchcore|R1|f0', 'patchcore|R2|f0']
    frames = {'a.png': {'defect': True}, 'b.png': {'defect': False}, 'c.png': {'defect': False}}
    refs = {'rawfabrid': {'rolls': {'Rollo1A': {'frames': frames}, 'Rollo2A': {'frames': frames}}},
            'tsfabrics': {'C1': [{'id': 'x/1', 'defect': True, 'defect_px': 40}, {'id': 'x/2', 'defect': False,
                                                                                    'defect_px': 0}]}}
    code = dict(V.FROZEN_P5, **{'rev_core.py': 'c', 'rev_run.py': 'r', 'kaggle_tsfabrics_rev.py': 'k'})
    prov = {'code_sha256': code, 'weights_sha256': {'w.pth': 'w'}, 'dino_repo': V.PINNED_DINO,
            'protocol_sha256': 'P', 'python': '3', 'torch': 't', 'numpy': 'n', 'device': 'cpu',
            'code_changed_since_start': []}
    imgs = [{'id': 'a.png', 'defect': True, 'defect_px': 10}, {'id': 'b.png', 'defect': False, 'defect_px': 0},
            {'id': 'c.png', 'defect': False, 'defect_px': 0}]

    def meta(**kw):
        m = {'question': 'Q1', 'dataset': 'rawfabrid', 'unit': 'Rollo1A', 'stage': 'full',
             'expected': {'question': 'Q1', 'dataset': 'rawfabrid', 'unit': 'Rollo1A', 'family': 'wrn50',
                          'arms': arms}, 'images': imgs, 'provenance': prov}
        m.update(kw)
        return m

    def run(m, corrupt=False, stem='rawfabrid__Rollo1A', stage='full', frozen='P', setup=None):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / stage
            _write_unit(d, stem, arms, m, len(m['images']), corrupt)
            if setup:
                setup(d)
            return V.check_inventory(d, {'rawfabrid__Rollo1A': arms}, 'q1', stage, frozen, refs)[0]

    ok = run(meta())
    check('validator accepts a complete, consistent full-stage unit', ok == [], ok)
    cases = {
        'corrupt npz (checksum differs from completion record)': (run(meta(), corrupt=True), 'checksum'),
        'stale output (protocol hash differs from the frozen protocol)':
            (run(meta(provenance=dict(prov, protocol_sha256='OLD'))), 'stale'),
        'protocol not frozen': (run(meta(), frozen=None), 'not frozen'),
        'altered Protocol 5 code': (run(meta(provenance=dict(prov, code_sha256=dict(code, **{'p5_core.py': 'X'})))),
                                    'frozen Protocol 5'),
        'unpinned DINOv2 source': (run(meta(provenance=dict(prov, dino_repo='facebookresearch/dinov2'))), 'pinned'),
        'missing provenance key': (run(meta(provenance={k: v for k, v in prov.items() if k != 'weights_sha256'})),
                                   'missing'),
        'code edited during the run': (run(meta(provenance=dict(prov, code_changed_since_start=['rev_run.py']))),
                                       'changed on disk'),
        'mislabeled unit (json says Rollo2A)': (run(meta(unit='Rollo2A')), 'label'),
        'mislabeled question': (run(meta(question='Q4')), 'label'),
        'smoke output placed in the full directory': (run(meta(stage='smoke')), 'stage'),
        'smoke-stage directory is never analysed': (run(meta(stage='smoke'), stage='smoke'), 'never analysed'),
        'timing-stage directory is never analysed': (run(meta(stage='timing'), stage='timing'), 'never analysed'),
        'smoke subset of images': (run(meta(images=imgs[:2])), 'missing'),
        'wrong image ID': (run(meta(images=[imgs[0], imgs[1], dict(imgs[2], id='z.png')])), 'unexpected'),
        'duplicated image ID': (run(meta(images=[imgs[0], imgs[1], imgs[1]])), 'duplicated'),
        'wrong defect flag': (run(meta(images=[dict(imgs[0], defect=False), imgs[1], imgs[2]])), 'defect flags'),
        'arm set differs': (run(meta(expected=dict(meta()['expected'], arms=arms[:1]))), 'arms'),
        'missing completion record': (run(meta(), setup=lambda d: (d / 'rawfabrid__Rollo1A.done').unlink()),
                                      'incomplete'),
        'interrupted write (tmp file, no record)':
            (run(meta(), setup=lambda d: [(d / 'rawfabrid__Rollo1A.done').unlink(),
                                          (d / 'rawfabrid__Rollo1A.npz').rename(d / 'rawfabrid__Rollo1A.tmp.npz'),
                                          (d / 'rawfabrid__Rollo1A.json').unlink()]), 'interrupted'),
        'unexpected extra file (renamed unit)':
            (run(meta(), setup=lambda d: _write_unit(d, 'rawfabrid__Rollo9A', arms, meta(), 3)), 'unexpected output'),
    }
    for name, (probs, key) in cases.items():
        check(f'validator rejects: {name}', any(key in p for p in probs), probs)
    # array length mismatch: images recorded do not match histograms
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / 'full'
        _write_unit(d, 'rawfabrid__Rollo1A', arms, meta(), 2)       # 2 histograms, 3 images recorded
        pr = V.check_inventory(d, {'rawfabrid__Rollo1A': arms}, 'q1', 'full', 'P', refs)[0]
        check('validator rejects: histogram count differs from image count', any('arrays' in p for p in pr), pr)
    # mixed identities across two otherwise valid files
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / 'full'
        _write_unit(d, 'rawfabrid__Rollo1A', arms, meta(), 3)
        m2 = meta(unit='Rollo2A', expected=dict(meta()['expected'], unit='Rollo2A'),
                  provenance=dict(prov, code_sha256=dict(code, **{'rev_run.py': 'r2'})))
        _write_unit(d, 'rawfabrid__Rollo2A', arms, m2, 3)
        pr = V.check_inventory(d, {'rawfabrid__Rollo1A': arms, 'rawfabrid__Rollo2A': arms}, 'q1', 'full', 'P', refs)[0]
        check('validator rejects: two code identities across files', any('identities' in p for p in pr), pr)
    # TSFabrics part C: Kaggle stage name and historical defect-pixel counts
    timgs = [{'id': 'x/1', 'kind': 'defect', 'defect_px': 40}, {'id': 'x/2', 'kind': 'normal', 'defect_px': 0}]
    tm = {'part': 'C', 'question': 'Q1', 'dataset': 'tsfabrics', 'unit': 'C1', 'cluster': 'C1', 'stage': 'C_full',
          'expected': {'question': 'Q1', 'dataset': 'tsfabrics', 'unit': 'C1', 'family': 'wrn50', 'arms': arms},
          'images': timgs, 'provenance': prov}
    for name, m, key in [('accepts a consistent TSFabrics part C unit', tm, None),
                         ('rejects: TSFabrics defect-pixel count differs', dict(tm, images=[dict(timgs[0], defect_px=41),
                                                                                      timgs[1]]), 'defect-pixel'),
                         ('rejects: TSFabrics smoke output in C_full', dict(tm, stage='C_smoke'), 'stage')]:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / 'C_full'
            _write_unit(d, 'C1', arms, m, 2)
            pr = V.check_inventory(d, {'C1': arms}, 'tsf_C', 'C_full', 'P', refs)[0]
            check(f'validator {name}', (pr == []) if key is None else any(key in p for p in pr), pr)


if __name__ == '__main__':
    numpy_tests()
    validator_tests()
    if '--torch' in sys.argv:
        torch_tests()
    print(f'\n{len(FAILS)} failed' if FAILS else '\nall passed')
    sys.exit(1 if FAILS else 0)
