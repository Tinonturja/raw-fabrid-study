"""OLP archive audit from the tar member list and the per-fabric dataset.json files (no images downloaded).

Inputs: audit/olp/members.tsv (offset, size, type, name, note) and audit/olp/files/Textile_*/dataset.json, written by
olp_remote_audit.py. Output: audit/olp/olp_annotation_audit.json and a printed summary.
Checks: per-fabric and per-subfolder counts of normal and anomalous pairs; file-name prefixes (c_/f_) against the
target field; numbering within subfolders (shared or separate counters for c_ and f_); front/back pairing; files listed
in dataset.json versus files present in the tar; instance classes, RLE areas against the stored area, connected
components; image sizes from the sampled PNG headers; exact byte-size collisions as a weak duplicate indicator.
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage

WS = Path(__file__).resolve().parents[1]
OLP = WS / 'audit' / 'olp'


def rle_counts(s):
    """COCO compressed RLE string to run lengths (pycocotools rleFrString)."""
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
    return flat.reshape(w, h).T            # COCO RLE is column-major


def main():
    members = {}
    png = {}
    for line in (OLP / 'members.tsv').read_text().splitlines():
        f = line.split('\t')
        if len(f) < 4:
            continue
        members[f[3]] = int(f[1])
        if len(f) > 4 and f[4].startswith('png '):
            png[f[3]] = f[4][4:]
    complete = (OLP / 'walk_complete.txt').exists()
    out = {'walk_complete': complete, 'members': len(members), 'fabrics': {}}
    tot = Counter()
    comp_sizes, inst_area, classes = [], [], Counter()
    for js in sorted((OLP / 'files').glob('Textile_*/dataset.json'), key=lambda p: int(p.parent.name.split('_')[1])):
        fab = js.parent.name
        d = json.loads(js.read_text())
        cats = {c['id']: c['name'] for c in d['categories']}
        imgs = d['images']
        ann_by_img = defaultdict(list)
        for a in d['annotations']:
            ann_by_img[a['image_id']].append(a)
        sub = defaultdict(lambda: Counter())
        idx = defaultdict(lambda: defaultdict(list))
        prefix_mismatch = pair_mismatch = missing = 0
        unparsed, positions = [], defaultdict(list)
        sizes = Counter()
        for im in imgs:
            fl, bl = im['path_fl'], im['path_bl']
            s = fl.split('/')[1]
            anom = im['target'] != [0]
            sub[s]['anomalous' if anom else 'normal'] += 1
            nf, nb = fl.split('/')[-1], bl.split('/')[-1]
            m = re.match(r'([a-z])_fl(\d+)\.png$', nf) or re.match(r'([a-z])_fl_(x\d+_y\d+)\.png$', nf)
            if m is None:
                unparsed.append(fl); continue
            pre, key = m.group(1), m.group(2)
            if key.startswith('x'):
                xs, ys = key[1:].split('_y')
                positions[s].append((int(xs), int(ys)))
            else:
                idx[s][pre].append(int(key))
            prefix_mismatch += (pre == 'f') != anom
            pair_mismatch += nb != nf.replace('_fl', '_bl', 1) or bl.split('/')[1] != s
            if complete:
                for p in (fl, bl):
                    missing += f'{fab}/{p[2:]}' not in members
            sizes[(im['height'], im['width'])] += 1
        n_inst = 0
        area_mismatch = 0
        for a in d['annotations']:
            mk = rle_mask(a['segmentation'])
            ar = int(mk.sum())
            area_mismatch += abs(ar - a['area']) > 0
            inst_area.append(ar)
            lab, n = ndimage.label(mk, structure=np.ones((3, 3)))
            comp_sizes += np.bincount(lab.ravel())[1:].tolist()
            classes[cats[a['category_id']]] += 1
            n_inst += 1
        anom_ids = {im['id'] for im in imgs if im['target'] != [0]}
        ann_ids = set(ann_by_img)
        listed = {f'{fab}/{im[k][2:]}' for im in imgs for k in ('path_fl', 'path_bl')}
        present = {m for m in members if m.startswith(fab + '/') and m.endswith('.png')}
        counters = {}
        for s, v in idx.items():
            c, f = set(v.get('c', [])), set(v.get('f', []))
            allnum = sorted(c | f)
            counters[s] = {'c': len(c), 'f': len(f), 'shared_numbers': len(c & f),
                           'range': [allnum[0], allnum[-1]] if allnum else None,
                           'gaps_in_union': (allnum[-1] - allnum[0] + 1 - len(allnum)) if allnum else None}
        size_coll = sum(n - 1 for n in Counter(members[p] for p in present).values() if n > 1) if present else None
        rec = {'pairs': len(imgs), 'normal': sum(v['normal'] for v in sub.values()),
               'anomalous': sum(v['anomalous'] for v in sub.values()),
               'subfolders': {s: dict(v) for s, v in sorted(sub.items())}, 'numbering': counters,
               'prefix_f_vs_target_mismatches': prefix_mismatch, 'fl_bl_pairing_mismatches': pair_mismatch,
               'instances': n_inst, 'anomalous_without_annotation': len(anom_ids - ann_ids),
               'annotations_on_normal_images': len(ann_ids - anom_ids),
               'rle_area_differs_from_stored_area': area_mismatch,
               'unparsed_names': unparsed[:5], 'n_unparsed': len(unparsed),
               'position_coded': {s: {'n': len(v), 'x_values': sorted({x for x, _ in v}),
                                      'y_step': sorted({b - a for a, b in zip(sorted({y for _, y in v}),
                                                                             sorted({y for _, y in v})[1:])}),
                                      'y_range': [min(y for _, y in v), max(y for _, y in v)]}
                                  for s, v in positions.items()},
               'image_sizes': {f'{h}x{w}': n for (h, w), n in sizes.items()},
               'targets': dict(Counter(str(im['target']) for im in imgs))}
        if complete:
            rec.update(listed_but_missing_in_tar=len(listed - present), png_in_tar_not_listed=len(present - listed),
                       exact_byte_size_collisions=size_coll)
        out['fabrics'][fab] = rec
        tot.update(pairs=len(imgs), normal=rec['normal'], anomalous=rec['anomalous'], instances=n_inst,
                   subfolders=len(sub))
    out['totals'] = dict(tot)
    out['classes'] = dict(classes)
    ia, cs = np.array(inst_area), np.array(comp_sizes)
    if len(ia):
        out['instance_area_px'] = {'median': float(np.median(ia)), 'p10': float(np.percentile(ia, 10)),
                                   'p90': float(np.percentile(ia, 90)), 'n': int(len(ia))}
        out['component_area_px'] = {'median': float(np.median(cs)), 'share_below_655': float((cs < 655).mean()),
                                    'n': int(len(cs))}
    out['png_header_sizes_sampled'] = dict(Counter(png.values()))
    (OLP / 'olp_annotation_audit.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'fabrics'}, indent=1))
    for f, r in out['fabrics'].items():
        print(f, r['pairs'], r['normal'], r['anomalous'], 'subfolders', {s: (v.get('normal', 0), v.get('anomalous', 0))
                                                                         for s, v in r['subfolders'].items()},
              'prefix_mism', r['prefix_f_vs_target_mismatches'], 'pair_mism', r['fl_bl_pairing_mismatches'],
              'shared_nums', sum(v['shared_numbers'] for v in r['numbering'].values()),
              'area_mism', r['rle_area_differs_from_stored_area'])


if __name__ == '__main__':
    main()
