"""Tests for the OLP extension (NumPy only). Usage: python code/olp_tests.py"""
import json, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import olp_core as O        # noqa: E402
import olp_analyze as A     # noqa: E402
import rev_core as R        # noqa: E402
import rev_validate as V    # noqa: E402

WS = Path(__file__).resolve().parents[1]
AUDIT = WS / 'audit' / 'olp' / 'files'
FAILS = []


def check(name, cond, detail=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{str(detail)[:300]}]' if detail and not cond else ''))
    if not cond:
        FAILS.append(name)


def rle_encode(mask):
    """COCO compressed RLE (column-major), the inverse of olp_core.rle_counts / rle_mask."""
    flat = mask.T.ravel().astype(np.uint8)
    cnts, cur, n = [], 0, 0
    for v in flat:
        if v != cur:
            cnts.append(n); n, cur = 0, v
        n += 1
    cnts.append(n)
    s = []
    for i, x in enumerate(cnts):
        if i > 2:
            x -= cnts[i - 2]
        more = True
        while more:
            c = x & 0x1f; x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            s.append(chr(c + 48))
    return ''.join(s)


def real_data_tests():
    names = sorted((p.parent.name for p in AUDIT.glob('Textile_*/dataset.json')), key=lambda n: int(n.split('_')[1]))
    check('38 fabrics in the audit copy', len(names) == 38, len(names))
    el = O.eligible_fabrics(AUDIT, names)
    check('eligibility rule reproduces the fixed list of 21 fabrics', tuple(sorted(el)) == tuple(sorted(O.ELIGIBLE)), el)
    inv = O.inventory(AUDIT)
    check('77 held-out scans', len(inv) == 77, len(inv))
    pairs = sum(len(v) for f in O.ELIGIBLE for v in O.load_fabric(AUDIT, f)[0].values())
    check('5,453 pairs in eligible fabrics', pairs == 5453, pairs)
    free = [(f, s) for f in O.ELIGIBLE for s, v in O.load_fabric(AUDIT, f)[0].items() if not any(x[1] for x in v)]
    check('defect-free held-out scans are Textile_6 scans 3, 4 and 6', sorted(free) ==
          [('Textile_6', '3'), ('Textile_6', '4'), ('Textile_6', '6')], free)
    scans, ann, d = O.load_fabric(AUDIT, 'Textile_8')
    fo = O.folds(scans)
    s0 = sorted(fo)[0]
    items, src = fo[s0]
    check('fold sources come only from other scans and are defect-free',
          all(not x.startswith(s0 + '/') and x.split('/')[-1].startswith('c_') for x in src) and len(src) > 0)
    check('fold tests every pair of the held-out scan once', sorted(i for i, _, _ in items) ==
          sorted(i for i, _, _ in scans[s0]))
    worst = min(len(O.folds(O.load_fabric(AUDIT, f)[0])[s][1]) for f in O.ELIGIBLE
                for s in O.load_fabric(AUDIT, f)[0])
    check(f'every fold has enough source images for 1,000 windows (min {worst})', O.bank_plan(worst)[0] == 1000)
    check('bank plan: 1,000 windows x 128 positions', O.bank_plan(78) == (1000, 128))
    a = d['annotations'][0]
    m = O.rle_mask(a['segmentation'])
    check('RLE decode equals the stored area', int(m.sum()) == a['area'])


def allocation_tests():
    hours = {'kaggle': {'A': 6, 'B': 5, 'C': 4, 'D': 1}, 'mac': {'A': 12, 'B': 10, 'C': 8, 'D': 2}}
    a1, l1, ok1 = O.allocate(hours, {'kaggle': 10, 'mac': 20})
    a2, l2, ok2 = O.allocate(hours, {'kaggle': 10, 'mac': 20})
    check('allocation is deterministic', a1 == a2 and l1 == l2)
    check('allocation keeps each fabric whole on one platform and respects capacities', ok1 and set(a1) == set(hours['mac']), (a1, l1))
    a3, l3, ok3 = O.allocate(hours, {'kaggle': 2, 'mac': 4})
    check('allocation reports infeasible capacities', not ok3, l3)
    a4, _, _ = O.allocate(hours, {'kaggle': 100, 'mac': 100}, {'kaggle': 5.5})
    check('a fabric longer than one Kaggle session is not assigned to Kaggle', a4['A'] == 'mac', a4)
    # banks always built on the Mac: a Kaggle fabric also loads the Mac with its bank hours
    cost = {'kaggle': {f: {'kaggle': hours['kaggle'][f], 'mac': 1.0} for f in hours['kaggle']},
            'mac': {f: {'mac': hours['mac'][f]} for f in hours['mac']}}
    a5, l5, ok5 = O.allocate(hours, {'kaggle': 10, 'mac': 20}, cost=cost)
    nk = sum(q == 'kaggle' for q in a5.values())
    check('split-cost allocation charges Mac bank hours for Kaggle fabrics',
          abs(l5['mac'] - (sum(hours['mac'][f] for f, q in a5.items() if q == 'mac') + nk)) < 1e-9 and
          abs(l5['kaggle'] - sum(hours['kaggle'][f] for f, q in a5.items() if q == 'kaggle')) < 1e-9, (a5, l5))
    check('split-cost allocation is deterministic', O.allocate(hours, {'kaggle': 10, 'mac': 20}, cost=cost) == (a5, l5, ok5))


def bank_file_tests():
    try:
        import torch
        import olp_run as OR
    except Exception as e:                                   # torch or the frozen Protocol 5 code not available here
        print('SKIP bank file tests:', type(e).__name__, e)
        return
    import tempfile
    M = OR.M
    prov = {'code_sha256': {n: 'h' + n for n in OR.BANK_SHARED_CODE}, 'weights_sha256': {'wide_resnet50_2-95faca4d.pth': 'w'},
            'platform': 'macbook', 'device': 'mps', 'torch': torch.__version__, 'n': np.int64(3)}   # real types
    g = torch.Generator().manual_seed(0)
    fits = O.OLP_FITS
    srcs = ['2/c_fl0000.png', '2/c_fl0001.png']
    built = {}
    for i, b in enumerate(fits):
        bank = torch.randn(32, 8, generator=g).half(); mu = torch.randn(8, generator=g); pr = torch.eye(8)
        info = {'base_seed': b, 'bank_sha256': M.digest(bank), 'mu_sha256': M.digest(mu), 'prec_sha256': M.digest(pr),
                'n_source_images': 2, 'sources': [[srcs[0], 0, 0], [srcs[1], 0, 256]]}
        built[f'f{i}'] = (bank, mu, pr, 100, info)
    with tempfile.TemporaryDirectory() as t:
        h = OR.save_banks(t, 'Textile_8', '1', fits, built, prov)
        got, h2 = OR.load_banks(t, 'Textile_8', '1', fits, srcs, dict(prov, platform='kaggle'))
        check('prebuilt banks round-trip with identical tensors and hash',
              h == h2 and all(torch.equal(got[k][0], built[k][0]) and torch.equal(got[k][2], built[k][2]) for k in built)
              and got['f0'][4]['prebuilt']['builder_platform'] == 'macbook')

        def refused(fn):
            try:
                fn()
            except SystemExit:
                return True
            return False
        check('prebuilt banks refused for another fold', refused(lambda: OR.load_banks(t, 'Textile_8', '2', fits, srcs, prov)))
        check('prebuilt banks refused for other seeds', refused(lambda: OR.load_banks(t, 'Textile_8', '1', (1, 2, 3), srcs, prov)))
        check('prebuilt banks refused for other source images',
              refused(lambda: OR.load_banks(t, 'Textile_8', '1', fits, srcs + ['2/c_fl0009.png'], prov)))
        check('prebuilt banks refused when built with different code',
              refused(lambda: OR.load_banks(t, 'Textile_8', '1', fits, srcs, dict(prov, code_sha256=dict(prov['code_sha256'], **{'olp_core.py': 'z'})))))
        f = Path(t) / 'Textile_8__1.pt'
        raw = bytearray(f.read_bytes()); raw[-1] ^= 0xFF; f.write_bytes(bytes(raw))
        check('prebuilt banks refused when the file differs from BANKS.sha256',
              refused(lambda: OR.load_banks(t, 'Textile_8', '1', fits, srcs, prov)))


def estimand_tests():
    m = np.zeros((7, 5), bool); m[2:4, 1:3] = True; m[6, 4] = True
    check('RLE encode/decode round trip', np.array_equal(O.rle_mask({'size': [7, 5], 'counts': rle_encode(m)}), m))
    rng = np.random.default_rng(0)
    nb = 60
    # three scans: two with defects, one defect-free; two arms that differ
    pix = []
    for s, has in enumerate([True, True, False]):
        y = np.zeros(400, bool)
        if has:
            y[:30] = True
        pix.append(y)
    hists, brute = {}, {}
    for arm, shift in (('a|R2|f0', 5), ('a|R1|f0', 0)):
        T, P, allb, ally = [], [], [], []
        for y in pix:
            b = np.clip(rng.integers(0, 40, len(y)) + shift * y, 0, nb - 1)
            T.append(np.bincount(b, minlength=nb)); P.append(np.bincount(b[y], minlength=nb))
            allb.append(b); ally.append(y)
        hists[arm] = (np.array(T, float), np.array(P, float))
        b, y = np.concatenate(allb), np.concatenate(ally)
        order = np.argsort(-b, kind='stable')
        bs, ys = b[order], y[order]
        ap, tp, seen, i = 0.0, 0, 0, 0
        while i < len(bs):
            j = i
            while j < len(bs) and bs[j] == bs[i]:
                j += 1
            tp += ys[i:j].sum(); seen += j - i; ap += ys[i:j].sum() * tp / seen; i = j
        brute[arm] = ap / y.sum()
    got = O.fabric_contrast(hists, 'a|R2', 'a|R1', 1)
    check('fabric-pooled AP includes the defect-free scan as negatives (equals brute force)',
          abs(got - (brute['a|R2|f0'] - brute['a|R1|f0'])) < 1e-12, (got, brute))
    one = O.fabric_contrast(hists, 'a|R2', 'a|R1', 1, np.array([2]))
    check('a defect-free scan alone has no defined AP (why pooling is needed)', np.isnan(one))
    fabs = {'F1': hists, 'F2': hists}
    hd = {'F1': np.array([True, True, False]), 'F2': np.array([True, True, False])}
    bt = O.two_stage_boot(fabs, hd, 'a|R2', 'a|R1', 1, reps=200)
    check('stratified two-stage bootstrap never produces an undefined AP', np.isfinite(bt).all())
    same = {'F1': {'a|R2|f0': hists['a|R1|f0'], 'a|R1|f0': hists['a|R1|f0']}}
    check('identical arms give contrast 0 in every draw',
          np.allclose(O.two_stage_boot(same, {'F1': hd['F1']}, 'a|R2', 'a|R1', 1, reps=50), 0))
    d = rng.normal(size=14)
    from itertools import product
    f = np.array(list(product([1, -1], repeat=14)))
    brute_p = float((np.abs((f * d).mean(1)) >= abs(d.mean()) - 1e-15).mean())
    check('exact chunked sign-flip equals brute force (14 values)', abs(O.signflip_exact(d) - brute_p) < 1e-12)


def validator_tests():
    arms = O.arms()
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'data'; (root / 'Textile_8').mkdir(parents=True)
        mk = np.zeros((O.H, O.W), bool); mk[100:140, 200:260] = True
        js = {'categories': [{'id': 1, 'name': 'Warp defects'}],
              'images': [{'id': 0, 'path_fl': './1/c_fl0000.png', 'path_bl': './1/c_bl0000.png', 'height': O.H,
                          'width': O.W, 'target': [0]},
                         {'id': 1, 'path_fl': './1/f_fl0001.png', 'path_bl': './1/f_bl0001.png', 'height': O.H,
                          'width': O.W, 'target': [1]}],
              'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'area': int(mk.sum()),
                               'segmentation': {'size': [O.H, O.W], 'counts': rle_encode(mk)}}]}
        (root / 'Textile_8' / 'dataset.json').write_text(json.dumps(js))
        imgs = [{'id': '1/c_fl0000.png', 'defect': False, 'defect_px': 0},
                {'id': '1/f_fl0001.png', 'defect': True, 'defect_px': int(mk.sum())}]
        code = dict(V.FROZEN_P5, **{k: 'h' for k in A.REQUIRED_CODE if k not in V.FROZEN_P5})
        manp = Path(t) / 'manifest.sha256'; manp.write_text('abc  Textile_8/1/c_fl0000.png\n')
        asgp = Path(t) / 'assignment.json'; asgp.write_text(json.dumps({'assignment': {'Textile_8': 'kaggle'}}))
        prov = {'code_sha256': code, 'weights_sha256': {'w': 'w'}, 'dino_repo': V.PINNED_DINO, 'protocol_sha256': 'P',
                'python': '3', 'torch': 't', 'numpy': 'n', 'device': 'cuda', 'platform': 'kaggle',
                'olp_files_manifest_sha256': V.fsha(manp), 'olp_manifest_is_canonical': True,
                'code_changed_since_start': [], 'olp_code_changed_since_start': []}

        banks = {f'f{i}': {'base_seed': b, 'bank_sha256': 'x',
                           'prebuilt': {'file': 'Textile_8__1.pt', 'file_sha256': 'y', 'builder_platform': 'macbook'}}
                 for i, b in enumerate(O.OLP_FITS)}

        def meta(**kw):
            m = {'question': 'OLP', 'dataset': 'olp', 'unit': 'Textile_8__1', 'fabric': 'Textile_8', 'scan': '1',
                 'stage': 'full', 'expected': {'unit': 'Textile_8__1', 'seeds': list(O.OLP_FITS), 'arms': arms},
                 'images': imgs, 'provenance': prov, 'banks': banks}
            m.update(kw)
            return m

        def run(m, stage='full', corrupt=False, frozen='P'):
            import rev_tests as RT
            d = Path(t) / f'o{np.random.randint(1e9)}' / stage
            RT._write_unit(d, 'Textile_8__1', arms, m, len(m['images']), corrupt)
            return A.validate(d, 'Textile_8__1', arms, stage, frozen, root, {}, manp, asgp)[0]

        ok = run(meta())
        check('OLP validator accepts a consistent full-stage unit', ok == [], ok)
        cases = {'corrupt npz': (run(meta(), corrupt=True), 'checksum'),
                 'smoke output in full': (run(meta(stage='smoke')), 'stage'),
                 'timing directory': (run(meta(stage='timing'), stage='timing'), 'only full-stage'),
                 'stale protocol': (run(meta(provenance=dict(prov, protocol_sha256='OLD'))), 'stale'),
                 'protocol not frozen': (run(meta(), frozen=None), 'not frozen'),
                 'code changed during run': (run(meta(provenance=dict(prov, olp_code_changed_since_start=['olp_run.py']))),
                                             'changed on disk'),
                 'altered Protocol 5 code': (run(meta(provenance=dict(prov, code_sha256=dict(code, **{'p5_models.py': 'x'})))),
                                             'frozen Protocol 5'),
                 'mislabeled scan': (run(meta(scan='2')), 'label'),
                 'missing image': (run(meta(images=imgs[:1])), 'missing'),
                 'wrong defect-pixel count': (run(meta(images=[imgs[0], dict(imgs[1], defect_px=5)])), 'defect-pixel'),
                 'images not checked against the canonical manifest':
                     (run(meta(provenance=dict(prov, olp_files_manifest_sha256='local'))), 'canonical manifest'),
                 'scored on the wrong platform': (run(meta(provenance=dict(prov, platform='macbook'))), 'platform'),
                 'banks built on Kaggle': (run(meta(banks={'f0': {'base_seed': 23017, 'bank_sha256': 'x'}})), 'banks: f0 built on kaggle'),
                 'banks prebuilt on Kaggle': (run(meta(banks={'f0': {'prebuilt': {'builder_platform': 'kaggle'}}})), 'built on kaggle'),
                 'no bank record': (run(meta(banks={})), 'no bank record'),
                 'back-light id instead of front-light': (run(meta(images=[imgs[0], dict(imgs[1], id='1/f_bl0001.png')])),
                                                         'unexpected')}
        for name, (pr, key) in cases.items():
            check(f'OLP validator rejects: {name}', any(key in p for p in pr), pr)


if __name__ == '__main__':
    if AUDIT.exists():
        real_data_tests()
    else:
        print('SKIP real-data tests (audit/olp/files not present here)')
    allocation_tests()
    bank_file_tests()
    estimand_tests()
    validator_tests()
    print(f'\n{len(FAILS)} failed' if FAILS else '\nall passed')
    sys.exit(1 if FAILS else 0)
