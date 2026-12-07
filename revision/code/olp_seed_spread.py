"""Reference for the Mac-Kaggle agreement: how much does a different bank seed change the same fold on the same Mac?
Builds the Textile_8 held-out-scan-1 bank with base seed 23027 (training images only, the 15 fetched images), scores the
same three bank-source images, and compares with the 23017 Mac dump (coreset overlap, field correlations).
Usage: python code/olp_seed_spread.py  -> results/olp_agree/seed_spread.json"""
import json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import olp_run as OR   # noqa: E402
import olp_core as O   # noqa: E402

WS = Path(__file__).resolve().parents[1]
S, M = OR.S, OR.M


def rank(x):
    o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r


@torch.inference_mode()
def main():
    dev = S.device()
    ds = OR.Olp(WS / 'olp_data')
    scans, _, _ = O.load_fabric(WS / 'olp_data', 'Textile_8')
    items, sources = O.folds(scans)['1']
    sources = [s for s in sources if ds.present('Textile_8', s)]
    fam = M.WRN(dev)
    dump = {}
    bank, mu, prec, nc, info = OR.build_bank(fam, ds, 'Textile_8', '1', sources, 23027, dump)
    scs = {'f0': S.scorers_for(fam, bank, mu, prec, nc, dev, True)}
    ref = np.load(WS / 'results' / 'olp_agree' / 'mac' / 'timing' / 'Textile_8__1__agree.npz')
    sa, sb = ref['f23017|coreset_index'], dump['f23027|coreset_index']
    out = {'coreset_jaccard_23017_vs_23027_same_mac': float(len(set(sa) & set(sb)) / len(set(sa) | set(sb))),
           'fields': {}}
    for j, iid in enumerate(sources[:3]):
        im = ds.load('Textile_8', iid)
        for lay, geo in (('R1', (None, None)), ('R2', (O.WINDOW, O.WINDOW))):
            for (bk, sn), fld in S.layout_fields(fam, scs, im, *geo).items():
                a = ref[f'field|{sn}|{lay}|f0|{j}'].ravel().astype(np.float64)
                b = fld[::4, ::4].ravel().astype(np.float64)
                rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-12)
                out['fields'][f'{sn}|{lay}|{j}'] = {'spearman': float(np.corrcoef(rank(a), rank(b))[0, 1]),
                                                   'p99_rel_diff': float(np.percentile(rel, 99))}
    out['fields_min_spearman'] = min(v['spearman'] for v in out['fields'].values() if v)
    (WS / 'results' / 'olp_agree' / 'seed_spread.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
