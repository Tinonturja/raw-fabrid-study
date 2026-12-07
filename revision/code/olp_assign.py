"""Protocol section 10.7 (revised): choose the OLP fit count and assign every eligible fabric to the Mac or Kaggle.

Usage (Mac, before the freeze): python code/olp_assign.py  -> code/olp_assignment.json (frozen with the code)
Inputs are the training-only timings of 1 December 2026 (timing/TIMING_REPORT.md), fixed here:
  Kaggle T4:  per bank 679 s (1 fit) / 682 s (3 fits, per bank); per pair 3.14 s (1 fit) / 6.33 s (3 fits);
              per extra source-image load 0.2 s (assumed, not measured); fetch 28 GB at 24 MB/s, apportioned by pairs.
  Mac (conservative = the slower of two measurements: bank x 210/114, pair x 26.7/10.3):
              per bank 210 s (1 fit) / 180 s (3 fits); per pair 26.7 s (1 fit) / 49.0 s (3 fits); load 0.087 s.
Capacities: Kaggle 45 GPU hours (two weekly quotas of 30 h minus 15 h reserved for TSFabrics parts B and C and reruns);
Mac 48 hours after the revision stages; no fabric longer than 11 h on Kaggle (12 h session limit).
Banks (revised 1 Dec 2026 evening, after the three-fit agreement check): every bank is built on the Mac
(olp_core.BANK_PLATFORM); a Kaggle fabric costs the Mac its bank builds and Kaggle its scoring, fetching and a bank-file
transfer of 30 s per fold (assumed, not measured; about 138 MB per fold).
Rule: 3 fits if a feasible assignment exists with 3 fits; otherwise 1 fit if feasible; otherwise OLP is not run."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import olp_core as O   # noqa: E402

WS = HERE.parent
ROOT = WS / 'audit' / 'olp' / 'files'
SEEDS = {1: (23017,), 3: (23017, 23027, 23037)}
P = {('kaggle', 1): {'bank_s': 679.0, 'image_s': 3.14, 'load_s': 0.2},
     ('kaggle', 3): {'bank_s': 682.0, 'image_s': 6.33, 'load_s': 0.2},
     ('mac', 1): {'bank_s': 210.0, 'image_s': 26.7, 'load_s': 0.087},
     ('mac', 3): {'bank_s': 98.0 * 210 / 114, 'image_s': 18.9 * 26.7 / 10.3, 'load_s': 0.087}}
CAPS = {'kaggle': 45.0, 'mac': 48.0}
SESSION = {'kaggle': 11.0}
FETCH_H = 28e9 / 24e6 / 3600
BANK_FILE_S = 30.0


def main():
    pairs = {f: sum(len(v) for v in O.load_fabric(ROOT, f)[0].values()) for f in O.ELIGIBLE}
    total = sum(pairs.values())
    result = {'rule': __doc__, 'evaluated': {}}
    for k in (3, 1):
        nfold = {f: len(O.load_fabric(ROOT, f)[0]) for f in O.ELIGIBLE}
        mac_full = {f: O.fabric_hours(ROOT, f, SEEDS[k], P[('mac', k)]) for f in O.ELIGIBLE}
        mac_bank = {f: O.bank_hours(ROOT, f, SEEDS[k], P[('mac', k)]) for f in O.ELIGIBLE}
        kag = {f: (pairs[f] * P[('kaggle', k)]['image_s'] + nfold[f] * BANK_FILE_S) / 3600 + FETCH_H * pairs[f] / total
               for f in O.ELIGIBLE}
        hours = {'kaggle': kag, 'mac': mac_full}
        cost = {'kaggle': {f: {'kaggle': kag[f], 'mac': mac_bank[f]} for f in O.ELIGIBLE},
                'mac': {f: {'mac': mac_full[f]} for f in O.ELIGIBLE}}
        assign, loads, ok = O.allocate(hours, CAPS, SESSION, cost=cost)
        result['evaluated'][k] = {'feasible': ok, 'loads_h': loads, 'assignment': assign,
                                  'mac_alone_h': sum(mac_full.values()),
                                  'mac_bank_h_for_kaggle_fabrics': sum(mac_bank[f] for f, q in assign.items() if q == 'kaggle'),
                                  'fabric_h': {f: {'kaggle_scoring': kag[f], 'mac_banks': mac_bank[f], 'mac_full': mac_full[f]}
                                               for f in O.ELIGIBLE}}
        if ok and 'fits' not in result:
            result.update(fits=k, seeds=list(SEEDS[k]), assignment=assign, loads_h=loads)
    if 'fits' not in result:
        result.update(fits=0, assignment={}, note='not feasible: OLP is not run in this revision')
    (HERE / 'olp_assignment.json').write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in result.items() if k not in ('rule', 'evaluated')}, indent=1))
    if result['fits'] and tuple(result['seeds']) != O.OLP_FITS:
        sys.exit(f'olp_core.OLP_FITS {O.OLP_FITS} differs from the rule outcome {result["seeds"]}: correct it')


if __name__ == '__main__':
    main()
