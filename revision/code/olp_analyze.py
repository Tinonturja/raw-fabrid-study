"""OLP extension analysis (protocol section 10): validation of every unit, then the fabric-pooled estimand.

Usage: python code/olp_analyze.py --root DATA [--stage full] [--allow-incomplete]
Refuses (exit 2, no comparison) unless every eligible held-out scan has a complete, checksum-valid, full-stage output
with the expected labels and arms, frozen-protocol provenance, unchanged code during its run, images checked against
the frozen canonical manifest, the platform assigned to its fabric (olp_assignment.json), one code/weights/protocol/
manifest identity across files (Mac and Kaggle outputs are pooled in results/olp/full/), and exactly the scan's image
IDs, defect flags and defect-pixel counts (recomputed from the annotations).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import olp_core as O        # noqa: E402
import rev_core as R        # noqa: E402
import rev_validate as V    # noqa: E402

WS = Path(__file__).resolve().parents[1]
REQUIRED_CODE = ('rev_core.py', 'rev_run.py', 'p5_core.py', 'p5_models.py', 'olp_core.py', 'olp_run.py')


def expected_images(root, fabric, scan, cache):
    if fabric not in cache:
        cache[fabric] = O.load_fabric(root, fabric)
    scans, ann, _ = cache[fabric]
    return {iid: (faulty, int(O.image_mask(ann, jid).sum()) if faulty else 0) for iid, faulty, jid in scans[scan]}


def validate(d, stem, arms, stage, frozen, root, cache, manifest_path=None, assignment_path=None):
    d = Path(d)
    npz, js, done = d / f'{stem}.npz', d / f'{stem}.json', d / f'{stem}.done'
    if not (npz.exists() and js.exists() and done.exists()):
        state = 'interrupted' if (d / f'{stem}.tmp.npz').exists() else \
            'incomplete (no completion record)' if npz.exists() or js.exists() else 'missing'
        return [f'{stem}: {state}'], None, None
    P = []
    meta = json.loads(js.read_text())
    rec = done.read_text().strip()
    if V.fsha(npz) != rec or meta.get('npz_sha256') != rec:
        P.append('checksum: npz, metadata and completion record disagree')
    if meta.get('stage') != d.name or d.name != 'full' or stage != 'full':
        P.append(f'stage: {meta.get("stage")!r} in {d.name!r}; only full-stage outputs are analysed')
    fabric, scan = stem.split('__')
    exp = meta.get('expected') or {}
    for k, v in (('question', 'OLP'), ('dataset', 'olp'), ('unit', stem), ('fabric', fabric), ('scan', scan)):
        if meta.get(k) != v:
            P.append(f'label: {k} recorded {meta.get(k)!r}, expected {v!r}')
    if exp.get('unit') != stem or exp.get('seeds') != list(O.OLP_FITS):
        P.append('label: expected block (unit or seeds) differs')
    if sorted(meta.get('arms', [])) != sorted(arms) or sorted(exp.get('arms', [])) != sorted(arms):
        P.append('arms: recorded arm set differs from the expected set')
    prov = meta.get('provenance') or {}
    for k in V.REQUIRED_PROV + ('olp_files_manifest_sha256',):
        if prov.get(k) in (None, '', {}):
            P.append(f'provenance: missing {k}')
    man = Path(manifest_path) if manifest_path else Path(__file__).resolve().parent / O.MANIFEST
    if not man.exists() or prov.get('olp_files_manifest_sha256') != V.fsha(man) or not prov.get('olp_manifest_is_canonical'):
        P.append('provenance: images not checked against the frozen canonical manifest')
    asg = Path(assignment_path) if assignment_path else Path(__file__).resolve().parent / 'olp_assignment.json'
    if not asg.exists():
        P.append('platform: no frozen assignment (olp_assignment.json)')
    else:
        want_plat = json.loads(asg.read_text())['assignment'].get(fabric)
        got_plat = 'kaggle' if prov.get('platform') == 'kaggle' else 'mac'
        if want_plat != got_plat:
            P.append(f'platform: scored on {got_plat}, assigned to {want_plat}')
    if not meta.get('banks'):
        P.append('banks: no bank record')
    for k, info in (meta.get('banks') or {}).items():       # protocol 10.7: every bank built on the Mac
        pb = info.get('prebuilt')
        built_on = 'kaggle' if (pb or {}).get('builder_platform', prov.get('platform')) == 'kaggle' else 'mac'
        if built_on != O.BANK_PLATFORM:
            P.append(f'banks: {k} built on {built_on}, protocol requires {O.BANK_PLATFORM}')
    if frozen is None or prov.get('protocol_sha256') != frozen:
        P.append('provenance: protocol not frozen or hash differs (stale)')
    if prov.get('code_changed_since_start') or prov.get('olp_code_changed_since_start'):
        P.append('provenance: code changed on disk during the run')
    if 'code_changed_since_start' not in prov or 'olp_code_changed_since_start' not in prov:
        P.append('provenance: no record of code changes during the run')
    code = prov.get('code_sha256') or {}
    for f in REQUIRED_CODE:
        if not code.get(f):
            P.append(f'provenance: no hash for {f}')
        elif f in V.FROZEN_P5 and code[f] != V.FROZEN_P5[f]:
            P.append(f'provenance: {f} differs from the frozen Protocol 5 code')
    imgs = meta.get('images') or []
    try:
        z = np.load(npz)
        for a in arms:
            b, t, p, off = (z[f'{a}|{x}'] for x in V.PARTS)
            if len(off) != len(imgs) + 1 or off[-1] != len(b) or np.any(np.diff(off) < 0) or np.any(p > t):
                P.append(f'arrays: arm {a} inconsistent'); break
    except Exception as e:
        P.append(f'arrays: unreadable ({e})')
    want = expected_images(root, fabric, scan, cache)
    ids = [r.get('id') for r in imgs]
    if len(ids) != len(set(ids)) or set(ids) != set(want):
        P.append(f'images: recorded {len(ids)} IDs ({len(set(ids))} distinct), expected {len(want)}; '
                 f'{len(set(want) - set(ids))} missing, {len(set(ids) - set(want))} unexpected')
    bad = [r['id'] for r in imgs if r.get('id') in want and
           (bool(r.get('defect')) != want[r['id']][0] or r.get('defect_px') != want[r['id']][1])]
    if bad:
        P.append(f'images: {len(bad)} defect flags or defect-pixel counts differ from the annotations')
    ident = json.dumps({'code': {k: code.get(k) for k in REQUIRED_CODE}, 'w': prov.get('weights_sha256'),
                        'p': prov.get('protocol_sha256'), 'm': prov.get('olp_files_manifest_sha256')}, sort_keys=True)
    return [f'{stem}: {x}' for x in P], meta, ident


def check(od, root, stage, frozen):
    inv = O.inventory(root)
    problems, ids, cache = [], {}, {}
    for stem, arms in inv.items():
        p, meta, ident = validate(od, stem, arms, stage, frozen, root, cache)
        problems += p
        if meta is not None:
            ids.setdefault(ident, []).append(stem)
    if len(ids) > 1:
        problems.append(f'{len(ids)} different code/model/protocol/data identities across files')
    if Path(od).exists():
        problems += [f'{f.stem}: unexpected output file' for f in sorted(Path(od).glob('*.npz'))
                     if not f.name.endswith('.tmp.npz') and f.stem not in inv]
    return problems, inv


def load_fabrics(od, inv):
    """{fabric: {arm: (T[scans, bins], P[scans, bins])}}, {fabric: has_defect per scan}, scan names."""
    data = {s: np.load(Path(od) / f'{s}.npz') for s in inv}
    nb = 1 + max(int(z[f'{a}|bins'].max()) for s, z in data.items() for a in inv[s] if len(z[f'{a}|bins']))
    fabrics, hd, names = {}, {}, {}
    for stem in sorted(inv):
        f, scan = stem.split('__')
        names.setdefault(f, []).append(scan)
    for f, scans in names.items():
        fabrics[f] = {}
        for a in O.arms():
            TP = [O.dense_sum(data[f'{f}__{s}'], a, nb) for s in scans]
            fabrics[f][a] = (np.stack([t for t, _ in TP]), np.stack([p for _, p in TP]))
        P0 = fabrics[f][O.arms()[0]][1]
        hd[f] = P0.sum(1) > 0
    return fabrics, hd, names


def analyse(od, inv):
    fabrics, hd, names = load_fabrics(od, inv)
    nf = len(O.OLP_FITS)
    out = {'fabrics': len(fabrics), 'scans': sum(len(v) for v in names.values()),
           'defect_free_scans': {f: [s for s, h in zip(names[f], hd[f]) if not h] for f in fabrics if not hd[f].all()}}
    for sn, role in (('patchcore', 'primary'), ('gauss', 'secondary')):
        out[f'{sn}|R2-R1'] = dict(O.summarise(fabrics, hd, f'{sn}|R2', f'{sn}|R1', nf, f'OLP {sn} R2 - R1'), role=role)
    per_scan = {}
    for f, h in fabrics.items():
        for k, s in enumerate(names[f]):
            if hd[f][k]:
                per_scan[f'{f}__{s}'] = O.fabric_contrast(h, 'patchcore|R2', 'patchcore|R1', nf, np.array([k]))
    out['per_scan_patchcore_R2-R1_descriptive_scans_with_defects'] = per_scan
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--stage', default='full')
    ap.add_argument('--allow-incomplete', action='store_true')
    a = ap.parse_args()
    fp = WS / 'protocol' / 'REVISION_PROTOCOL.sha256'
    frozen = fp.read_text().split()[0] if fp.exists() else None
    od = WS / 'results' / 'olp' / a.stage
    problems, inv = check(od, a.root, a.stage, frozen)
    od.mkdir(parents=True, exist_ok=True)
    (od / 'inventory_check.json').write_text(json.dumps(problems, indent=1))
    if problems:
        print('INCOMPLETE OR INCONSISTENT: no comparisons computed.')
        for p in problems[:40]:
            print('  ', p)
        sys.exit(0 if a.allow_incomplete else 2)
    (od / 'analysis.json').write_text(json.dumps(analyse(od, inv), indent=1))
