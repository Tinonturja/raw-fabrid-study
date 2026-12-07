"""Analysis of the revision runs from saved histograms (no images needed).

Usage: python code/rev_analyze.py q1|q2|q3|q4 [--stage full] [--tsf-c DIR] [--tsf-b DIR]
       [--allow-incomplete]
Before any comparison every expected unit file is validated (rev_validate.py: completeness, checksum against the
completion record, stage, labels, provenance against the frozen protocol and frozen Protocol 5 code, array integrity,
exact image IDs). If anything fails, the problems are written to inventory_check.json, no comparison is computed and
the exit status is 2. --allow-incomplete only changes the exit status to 0 (for monitoring a run in progress); it
never computes comparisons. Smoke and timing outputs are never analysed.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_core as R  # noqa: E402
import rev_validate as V  # noqa: E402

WS = Path(__file__).resolve().parents[1]
STUDY = WS.parent / 'Final Package' / 'repository' / 'study'
def load(npz, arms):
    z = np.load(npz)
    nb = max(int(z[f'{a}|bins'].max()) for a in arms if len(z[f'{a}|bins'])) + 1
    out = {}
    for a in arms:
        b, t, p, off = (z[f'{a}|{x}'] for x in ('bins', 'tot', 'pos', 'off'))
        n = len(off) - 1
        T = np.zeros((n, nb)); P = np.zeros((n, nb))
        for i in range(n):
            s = slice(off[i], off[i + 1])
            T[i, b[s]] = t[s]; P[i, b[s]] = p[s]
        out[a] = (T, P)
    return out


def pooled_ap(T, P, w=None):
    w = np.ones(len(T)) if w is None else w
    return float(R.ap_from_hist(w @ T, w @ P)[0])


def summarise_units(M, units, label):
    """M: (units, fits) contrasts; fits nested in units (each unit's banks are built for that unit only)."""
    M = np.asarray(M, float)
    um = M.mean(1)
    res = {'estimand': 'mean over units of the within-unit mean over fits',
           'estimate': float(um.mean()), 'ci95_two_stage_units_then_fits': R.ci(R.nested_unit_rep_boot(M)),
           'ci95_units_only_fit_means': R.ci(R.unit_boot(um)), 'signflip_p_fit_means': R.signflip_p(um),
           'units_negative': int((um < 0).sum()), 'n_units': len(um),
           'between_unit_sd': float(um.std(ddof=1)) if len(um) > 1 else None,
           'mean_within_unit_fit_sd': float(M.std(1, ddof=1).mean()) if M.shape[1] > 1 else None,
           'per_fit_means': M.mean(0).round(6).tolist(),
           'per_unit': {u: {'fit_mean': float(um[i]), 'fits': M[i].round(6).tolist()} for i, u in enumerate(units)},
           'leave_one_unit_out': R.leave_one_out(dict(zip(units, um)))}
    res['estimate_le_-0.01_and_two_stage_upper_below_0'] = bool(res['estimate'] <= -0.01 and
                                                               res['ci95_two_stage_units_then_fits'][1] < 0)
    c = res['ci95_two_stage_units_then_fits']
    print(f'{label:52s} {res["estimate"]:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}] {res["units_negative"]}/{res["n_units"]} neg')
    return res


def pooled_whole_study(h, x_arms, y_arms, label):
    """One cohort, one bank per fit applied to all images (AITEX). Primary: fit-averaged contrast with strips and
    fits resampled (whole_study_avg_boot). Secondary: a single randomly drawn fit (whole_study_fit_boot)."""
    Tx = np.stack([h[a][0] for a in x_arms]); Px = np.stack([h[a][1] for a in x_arms])
    Ty = np.stack([h[a][0] for a in y_arms]); Py = np.stack([h[a][1] for a in y_arms])
    per = [pooled_ap(Tx[i], Px[i]) - pooled_ap(Ty[i], Py[i]) for i in range(len(x_arms))]
    res = {'per_fit': per, 'estimate_fit_average': float(np.mean(per)),
           'ci95_fit_average_strips_and_fits': R.ci(R.whole_study_avg_boot(Tx, Px, Ty, Py)),
           'ci95_single_random_fit': R.ci(R.whole_study_fit_boot(Tx, Px, Ty, Py)),
           'ci95_per_fit_strips_only': [R.ci(R.whole_study_fit_boot(Tx[i:i + 1], Px[i:i + 1], Ty[i:i + 1], Py[i:i + 1]))
                                       for i in range(len(x_arms))]}
    c = res['ci95_fit_average_strips_and_fits']
    print(f'{label:52s} {res["estimate_fit_average"]:+.5f} [{c[0]:+.4f}, {c[1]:+.4f}] fits {np.round(per, 5)}')
    return res


def q1(a):
    od = WS / 'results' / 'q1' / a.stage
    out = {}
    inv = R.inventory('q1')
    nf = len(R.BASE_SEEDS)
    rf = [s for s in inv if s.startswith('rawfabrid')]
    H = {s: load(od / f'{s}.npz', inv[s]) for s in inv}
    for sc in ('patchcore', 'gauss'):
        M = [[pooled_ap(*H[s][f'{sc}|R2|f{i}']) - pooled_ap(*H[s][f'{sc}|R1|f{i}']) for i in range(nf)] for s in rf]
        out[f'rawfabrid|{sc}'] = summarise_units(M, [s.split('__')[1] for s in rf], f'Q1 RAW-FABRID {sc} R2-R1')
        out[f'aitex|{sc}'] = pooled_whole_study(H['aitex__aitex'], [f'{sc}|R2|f{i}' for i in range(nf)],
                                                [f'{sc}|R1|f{i}' for i in range(nf)], f'Q1 AITEX {sc} R2-R1')
    if a.tsf_c:
        invt = R.inventory('tsf_C')
        Ht = {c: load(Path(a.tsf_c) / f'{c}.npz', invt[c]) for c in invt}
        for sc in ('patchcore', 'gauss'):
            M = [[pooled_ap(*Ht[c][f'{sc}|R2|f{i}']) - pooled_ap(*Ht[c][f'{sc}|R1|f{i}']) for i in range(nf)] for c in invt]
            out[f'tsfabrics|{sc}'] = summarise_units(M, list(invt), f'Q1 TSFabrics {sc} R2-R1')
    return out


ESTIMANDS = {'E_bank,full': (('Bfull', 'R1'), ('Btile', 'R1')), 'E_bank,tile': (('Bfull', 'R2'), ('Btile', 'R2')),
             'E_layout,matched': (('Bfull', 'R1'), ('Btile', 'R2')), 'E_layout,tilebank': (('Btile', 'R2'), ('Btile', 'R1'))}


def e2_keys(fam, b, l, s, sel=None):
    return f'{fam}_{b}_{l}_s{s}' if sel is None else f'dino|{l}|{b}_{sel}_s{s}'


def e2_unit_matrix(h, fam, est, sel=None):
    (bx, lx), (by, ly) = ESTIMANDS[est]
    return [pooled_ap(*h[e2_keys(fam, bx, lx, s, sel)]) - pooled_ap(*h[e2_keys(fam, by, ly, s, sel)]) for s in R.E2_SEEDS]


def q2(a):
    out = {}
    od = WS / 'results' / 'q2' / a.stage
    h = load(od / 'aitex__aitex.npz', R.e2_arms())
    for fam in ('D', 'W'):
        for est, ((bx, lx), (by, ly)) in ESTIMANDS.items():
            out[f'aitex|{fam}|{est}'] = pooled_whole_study(
                h, [e2_keys(fam, bx, lx, s) for s in R.E2_SEEDS], [e2_keys(fam, by, ly, s) for s in R.E2_SEEDS],
                f'Q2 AITEX {fam} {est}')
    if a.tsf_b:
        invt = R.inventory('tsf_B')
        Ht = {k: load(Path(a.tsf_b) / f'{k}.npz', v) for k, v in invt.items()}
        for fam in ('D', 'W'):
            for est in ESTIMANDS:
                M = [e2_unit_matrix(Ht[f'{c}__cluster'], fam, est) for c in R.TSF_CLUSTERS]
                out[f'tsfabrics|cluster|{fam}|{est}'] = summarise_units(M, R.TSF_CLUSTERS, f'Q2 TSF cluster {fam} {est}')
                # regime comparison on identical clusters only, paired within cluster and seed
                Mg = [e2_unit_matrix(Ht[f'{c}__group'], fam, est) for c in R.TSF_GROUP_REGIME]
                Mc = [e2_unit_matrix(Ht[f'{c}__cluster'], fam, est) for c in R.TSF_GROUP_REGIME]
                out[f'tsfabrics|group-minus-cluster|{fam}|{est}'] = summarise_units(
                    np.subtract(Mg, Mc), R.TSF_GROUP_REGIME, f'Q2 TSF group-cluster {fam} {est}')
    return out


def q3(a):
    od = WS / 'results' / 'q3' / a.stage
    units = R.RF_ROLLS
    H = [load(od / f'rawfabrid__{u}.npz', R.q3_arms()) for u in units]
    out = {}
    for est in ESTIMANDS:
        for sel in ('rand', 'greedy'):
            out[f'{sel}|{est}'] = summarise_units([e2_unit_matrix(h, 'D', est, sel) for h in H], units, f'Q3 {sel} {est}')
        M = [np.subtract(e2_unit_matrix(h, 'D', est, 'greedy'), e2_unit_matrix(h, 'D', est, 'rand')) for h in H]
        out[f'greedy-minus-rand|{est}'] = summarise_units(M, units, f'Q3 greedy - rand {est}')
    return out


def q4(a):
    od = WS / 'results' / 'q4' / a.stage
    inv = R.inventory('q4')
    nf = len(R.Q4_FITS)
    out = {}
    for ds in ('rawfabrid', 'aitex'):
        sizes = [f'{h}x{w}' for h, w in R.Q4_SIZES[ds]]
        for fam, sn in (('wrn50', 'patchcore'), ('dino', 'dino')):
            stems = [s for s in inv if s.startswith(ds) and s.endswith(fam)]
            H = {s: load(od / f'{s}.npz', inv[s]) for s in stems}
            for g in sizes:
                defs = {f'fixed-bank layout: R2_{g}|B{g} - R1|B{g}': ((f'R2_{g}', f'B{g}'), ('R1', f'B{g}')),
                        f'fixed-bank window size: R2_{g}|B256 - R2_256|B256': ((f'R2_{g}', 'B256x256'), ('R2_256x256', 'B256x256')),
                        f'matched pipelines: R2_{g}|B{g} - R1|Bfull': ((f'R2_{g}', f'B{g}'), ('R1', 'Bfull'))}
                for name, ((lx, bx), (ly, by)) in defs.items():
                    xs = [f'{sn}|{lx}|{bx}_f{i}' for i in range(nf)]
                    ys = [f'{sn}|{ly}|{by}_f{i}' for i in range(nf)]
                    if ds == 'aitex':
                        out[f'{ds}|{fam}|{name}'] = pooled_whole_study(H[stems[0]], xs, ys, f'Q4 {ds} {fam} {name}')
                    else:
                        M = [[pooled_ap(*H[s][x]) - pooled_ap(*H[s][y]) for x, y in zip(xs, ys)] for s in stems]
                        out[f'{ds}|{fam}|{name}'] = summarise_units(M, [s.split('__')[1] for s in stems],
                                                                    f'Q4 {ds} {fam} {name}')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('question', choices=('q1', 'q2', 'q3', 'q4'))
    ap.add_argument('--stage', default='full')
    ap.add_argument('--tsf-c')
    ap.add_argument('--tsf-b')
    ap.add_argument('--allow-incomplete', action='store_true')
    ap.add_argument('--records', default=str(Path(__file__).resolve().parent / 'tsfabrics_historical_records.json'))
    a = ap.parse_args()
    ap_ = WS / 'protocol' / 'REVISION_PROTOCOL.sha256'
    frozen = ap_.read_text().split()[0] if ap_.exists() else None
    refs, ref_problems = V.load_references(STUDY, a.records)
    od = WS / 'results' / a.question / a.stage
    checks = {'references': ref_problems,
              a.question: V.check_inventory(od, R.inventory(a.question), a.question, a.stage, frozen, refs)[0]}
    if a.question == 'q1' and a.tsf_c:
        checks['tsf_C'] = V.check_inventory(a.tsf_c, R.inventory('tsf_C'), 'tsf_C', Path(a.tsf_c).name, frozen, refs)[0]
    if a.question == 'q2' and a.tsf_b:
        checks['tsf_B'] = V.check_inventory(a.tsf_b, R.inventory('tsf_B'), 'tsf_B', Path(a.tsf_b).name, frozen, refs)[0]
    problems = [p for v in checks.values() for p in v]
    od.mkdir(parents=True, exist_ok=True)
    (od / 'inventory_check.json').write_text(json.dumps(checks, indent=1))
    if problems:
        print('INCOMPLETE OR INCONSISTENT: no comparisons computed.')
        for p in problems[:40]:
            print('  ', p)
        sys.exit(0 if a.allow_incomplete else 2)
    res = {'q1': q1, 'q2': q2, 'q3': q3, 'q4': q4}[a.question](a)
    (od / 'analysis.json').write_text(json.dumps(res, indent=1))
