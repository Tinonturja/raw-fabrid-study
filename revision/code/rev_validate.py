"""Validation of saved revision outputs before any analysis (NumPy only, no images).

A unit file is analysed only if all of the following hold. Anything else is reported and blocks every comparison.

1. Complete: the npz, its json metadata and its completion record (.done) all exist. A leftover *.tmp.npz or a
   missing .done means the unit was interrupted; the runner discards such files on resume and reruns the unit from the
   same seeds. The analyzer never reads them.
2. Checksum: SHA-256 of the npz equals the completion record and the `npz_sha256` recorded in the json.
3. Stage: the json `stage` equals the directory it sits in, and only full-stage directories are analysed. Smoke
   (`--limit`) and timing outputs are never analysed, whatever directory they are found in.
4. Labels: question, dataset, unit, family and (TSFabrics part B) regime in the json equal those implied by the file
   name and the expected inventory, and the recorded arm set equals the expected arm set.
5. Provenance: the required keys are present; the protocol hash equals the frozen REVISION_PROTOCOL.sha256; the frozen
   Protocol 5 files have their commit-4688a36 hashes; the DINOv2 hub source is the pinned commit; no code file changed
   on disk between process start and the save (code hashes are taken at import); all files of one question share one
   identity (required code files, weights, DINOv2 source, protocol).
6. Arrays: every arm has bins/tot/pos/off, one histogram per recorded image, monotone offsets, 0 <= pos <= tot.
7. Images: the recorded image IDs are exactly the expected test set for that unit (no missing, extra or duplicated
   IDs), with the expected defect flags, and for TSFabrics the historical defect-pixel counts.
8. Q3 only: the sampling record exists and matches the hash stored in the json.
Files in the directory that the inventory does not expect are reported as unexpected (a renamed or misplaced file).
"""
import hashlib, json
from pathlib import Path

import numpy as np

PINNED_DINO = 'facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8'
FROZEN_P5 = {   # repository commit 4688a36, unchanged since the Protocol 5 runs
    'p5_core.py': 'f5ad6ceaa76bd9af4c1259d1401f462d15e581b920bdf344f0f1dc944856fc4c',
    'p5_e2_bank_layout.py': 'adec5d3eb89f218f0db65b30be22471908ea96e6418856fc7ca85da7f10ec9dd',
    'p5_models.py': '278ccf5caa335cfdcd583c66a8b28025c53f8d8f1148a1b1d87bc705f6ac1baa',
    'p5_run.py': '66d342de156f3d02ff11136531c7bb242e2ad08ac57260858bb5d12070bac85c',
    'p5_tsfabrics_run.py': '70f443b0b1e99aa4eaf4365d0192667996adc6b808aa3784e652b9c15ddcd176'}
QUESTION_LABEL = {'q1': 'Q1', 'q2': 'Q2', 'q3': 'Q3', 'q4': 'Q4', 'tsf_C': 'Q1', 'tsf_B': 'Q2'}
FULL_STAGE = {'q1': 'full', 'q2': 'full', 'q3': 'full', 'q4': 'full', 'tsf_C': 'C_full', 'tsf_B': 'B_full'}
REQUIRED_CODE = {
    'q1': ('rev_core.py', 'rev_run.py', 'p5_core.py', 'p5_models.py'),
    'q4': ('rev_core.py', 'rev_run.py', 'p5_core.py', 'p5_models.py'),
    'q2': ('rev_core.py', 'rev_run.py', 'p5_core.py', 'p5_models.py', 'p5_e2_bank_layout.py'),
    'q3': ('rev_core.py', 'rev_run.py', 'p5_core.py', 'p5_models.py', 'p5_e2_bank_layout.py'),
    'tsf_C': ('rev_core.py', 'rev_run.py', 'kaggle_tsfabrics_rev.py', 'p5_core.py', 'p5_models.py',
              'p5_tsfabrics_run.py'),
    'tsf_B': ('rev_core.py', 'rev_run.py', 'kaggle_tsfabrics_rev.py', 'p5_core.py', 'p5_models.py',
              'p5_tsfabrics_run.py', 'p5_e2_bank_layout.py')}
REQUIRED_PROV = ('code_sha256', 'weights_sha256', 'dino_repo', 'protocol_sha256', 'python', 'torch', 'numpy', 'device')
PARTS = ('bins', 'tot', 'pos', 'off')


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def stem_labels(question, stem):
    """Labels implied by an output file name."""
    p = stem.split('__')
    lab = {'question': QUESTION_LABEL[question], 'family': None, 'regime': None}
    if question in ('q1', 'q2', 'q3'):
        lab.update(dataset=p[0], unit=p[1])
    elif question == 'q4':
        lab.update(dataset=p[0], unit=p[1], family=p[2])
    elif question == 'tsf_C':
        lab.update(dataset='tsfabrics', unit=p[0])
    else:
        lab.update(dataset='tsfabrics', unit=p[0], regime=p[1])
    return lab


def load_references(study_dir, records_path):
    """Expected test sets from the hash-checked manifests and the historical TSFabrics records."""
    refs, problems = {}, []
    for ds in ('rawfabrid', 'aitex'):
        mp = Path(study_dir) / 'manifests' / f'{ds}_manifest.json'
        hp = mp.with_suffix('.sha256')
        if not mp.exists():
            problems.append(f'{ds} manifest missing'); continue
        if hp.exists() and fsha(mp) != hp.read_text().split()[0]:
            problems.append(f'{ds} manifest does not match its recorded hash')
        refs[ds] = json.loads(mp.read_text())
    if records_path and Path(records_path).exists():
        refs['tsfabrics'] = json.loads(Path(records_path).read_text())
    return refs, problems


def expected_images(refs, dataset, unit):
    """{image id: (defect, defect_px or None)} for one unit's full test set, or None if unknown."""
    if dataset == 'rawfabrid' and 'rawfabrid' in refs:
        fr = refs['rawfabrid']['rolls'].get(unit, {}).get('frames', {})
        return {f: (bool(q['defect']), None) for f, q in fr.items()}
    if dataset == 'aitex' and 'aitex' in refs:
        return {n: (r['role'] == 'evaluation_defective', None) for n, r in refs['aitex']['images'].items()
                if r['role'] in ('evaluation_defective', 'evaluation_clean')}
    if dataset == 'tsfabrics' and 'tsfabrics' in refs:
        return {r['id']: (bool(r['defect']), int(r['defect_px'])) for r in refs['tsfabrics'].get(unit, [])}
    return None


def identity(prov, question):
    code = prov.get('code_sha256') or {}
    return json.dumps({'code': {k: code.get(k) for k in REQUIRED_CODE[question]},
                       'weights': prov.get('weights_sha256'), 'dino': prov.get('dino_repo'),
                       'protocol': prov.get('protocol_sha256')}, sort_keys=True)


def validate_unit(directory, stem, arms, question, stage, frozen_protocol, refs):
    """Returns (problems, meta or None, identity string or None)."""
    d = Path(directory)
    npz, js, done = d / f'{stem}.npz', d / f'{stem}.json', d / f'{stem}.done'
    if not (npz.exists() and js.exists() and done.exists()):
        tmp = d / f'{stem}.tmp.npz'
        state = 'interrupted (temporary file, no completion record)' if tmp.exists() else \
            'incomplete (no completion record)' if npz.exists() or js.exists() else 'missing'
        return [f'{stem}: {state}'], None, None
    P = []
    try:
        meta = json.loads(js.read_text())
    except Exception as e:
        return [f'{stem}: metadata unreadable ({e})'], None, None
    rec = done.read_text().strip()
    if fsha(npz) != rec:
        P.append('checksum: npz does not match its completion record (corrupt or altered)')
    if meta.get('npz_sha256') != rec:
        P.append('checksum: metadata hash does not match the completion record')
    # stage
    if meta.get('stage') != d.name:
        P.append(f'stage: recorded {meta.get("stage")!r} but stored in {d.name!r}')
    if stage != FULL_STAGE[question] or meta.get('stage') != FULL_STAGE[question]:
        P.append(f'stage: {meta.get("stage")!r} is not a full-stage output; smoke and timing outputs are never analysed')
    # labels
    lab = stem_labels(question, stem)
    exp = meta.get('expected') or {}
    got = {'question': meta.get('question'), 'dataset': meta.get('dataset'),
           'unit': meta.get('unit') or meta.get('cluster'), 'family': meta.get('family') or exp.get('family'),
           'regime': meta.get('regime') or exp.get('regime')}
    for k, v in lab.items():
        if v is not None and got[k] != v:
            P.append(f'label: {k} recorded {got[k]!r}, file name implies {v!r}')
    for k in ('question', 'dataset', 'unit'):
        if k in exp and exp[k] != got[k]:
            P.append(f'label: expected-block {k} {exp[k]!r} differs from recorded {got[k]!r}')
    if sorted(meta.get('arms', [])) != sorted(arms) or sorted(exp.get('arms', [])) != sorted(arms):
        P.append('arms: recorded arm set differs from the expected set')
    # provenance
    prov = meta.get('provenance') or {}
    miss = [k for k in REQUIRED_PROV if prov.get(k) in (None, '', {})]
    if miss:
        P.append(f'provenance: missing {miss}')
    if 'code_changed_since_start' not in prov:
        P.append('provenance: no record of whether the code changed during the run')
    elif prov['code_changed_since_start']:
        P.append(f'provenance: code changed on disk during the run {prov["code_changed_since_start"]}')
    if frozen_protocol is None:
        P.append('provenance: the protocol is not frozen (no REVISION_PROTOCOL.sha256), so no output is valid')
    elif prov.get('protocol_sha256') != frozen_protocol:
        P.append('provenance: stale, protocol hash differs from the frozen protocol')
    if prov.get('dino_repo') != PINNED_DINO:
        P.append('provenance: DINOv2 source is not the pinned commit')
    code = prov.get('code_sha256') or {}
    for f in REQUIRED_CODE[question]:
        if not code.get(f):
            P.append(f'provenance: no hash for {f}')
        elif f in FROZEN_P5 and code[f] != FROZEN_P5[f]:
            P.append(f'provenance: {f} differs from the frozen Protocol 5 code')
    # arrays
    imgs = meta.get('images') or []
    n = len(imgs)
    try:
        z = np.load(npz)
        for a in arms:
            b, t, p, off = (z[f'{a}|{x}'] for x in PARTS)
            if len(off) != n + 1:
                P.append(f'arrays: arm {a} has {len(off) - 1} histograms for {n} images'); break
            if off[0] != 0 or np.any(np.diff(off) < 0) or off[-1] != len(b) or len(t) != len(b) or len(p) != len(b):
                P.append(f'arrays: arm {a} offsets inconsistent'); break
            if len(b) and (b.min() < 0 or np.any(p < 0) or np.any(p > t)):
                P.append(f'arrays: arm {a} histogram values invalid'); break
    except Exception as e:
        P.append(f'arrays: unreadable or missing ({type(e).__name__}: {e})')
    # images
    want = expected_images(refs, lab['dataset'], lab['unit'])
    ids = [r.get('id') for r in imgs]
    if want is None:
        P.append('images: no reference test set available for this unit')
    else:
        dup = len(ids) - len(set(ids))
        missing, extra = set(want) - set(ids), set(ids) - set(want)
        if dup or missing or extra:
            P.append(f'images: {len(missing)} missing, {len(extra)} unexpected, {dup} duplicated IDs '
                     f'(recorded {len(ids)}, expected {len(want)})')
        bad_flag = bad_px = 0
        for r in imgs:
            if r.get('id') not in want:
                continue
            wd, wpx = want[r['id']]
            dflag = r['defect'] if 'defect' in r else r.get('kind') == 'defect'
            bad_flag += bool(dflag) != wd
            bad_px += wpx is not None and r.get('defect_px') != wpx
        if bad_flag:
            P.append(f'images: {bad_flag} defect flags differ from the reference')
        if bad_px:
            P.append(f'images: {bad_px} defect-pixel counts differ from the historical records')
    if question == 'q3':
        sp = d / f'{stem}__sampling.npz'
        if not sp.exists() or fsha(sp) != meta.get('sampling_npz_sha256'):
            P.append('q3: sampling record missing or does not match its recorded hash')
    return [f'{stem}: {x}' for x in P], meta, identity(prov, question)


def check_inventory(directory, inv, question, stage, frozen_protocol, refs):
    """Validate every expected unit; report unexpected files and mixed identities. Returns (problems, metas)."""
    problems, metas, ids = [], {}, {}
    d = Path(directory)
    for stem, arms in inv.items():
        p, meta, ident = validate_unit(d, stem, arms, question, stage, frozen_protocol, refs)
        problems += p
        if meta is not None:
            metas[stem] = meta
            ids.setdefault(ident, []).append(stem)
    if len(ids) > 1:
        problems.append(f'{len(ids)} different code/model/protocol identities across files: '
                        + '; '.join(f'{len(v)} files incl. {v[0]}' for v in ids.values()))
    if d.exists():
        for f in sorted(d.glob('*.npz')):
            s = f.name[:-4]
            if s.endswith('.tmp') or s.endswith('__sampling'):
                continue
            if s not in inv:
                problems.append(f'{s}: unexpected output file (not in the expected inventory)')
    return problems, metas
