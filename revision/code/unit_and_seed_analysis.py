"""Unit-level, leave-one-unit-out and bank-seed analyses from saved analysis files only (no new inference).

Reads Final Package/repository/study/results_p5/*. Writes analysis/unit_and_seed_analysis.json and .md.
Resampling follows the paper: units resampled with replacement, equal weights, 2000 draws, seed 13017.
"""
import json, itertools, pathlib, numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2] / "Final Package/repository/study/results_p5"
OUT = pathlib.Path(__file__).resolve().parents[1] / "analysis"
B, SEED = 2000, 13017

def boot_mean(x, seed=SEED):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

def signflip(x):
    x = np.asarray(x, float); obs = abs(x.mean()); n = len(x)
    s = np.array(list(itertools.product([1, -1], repeat=n)))
    return float(np.mean(np.abs((s * x).mean(1)) >= obs - 1e-15))

def unit_block(per_unit):
    names = list(per_unit); x = np.array([per_unit[k] for k in names])
    res = {"per_unit": per_unit, "mean": float(x.mean()), "ci95_unit_bootstrap": boot_mean(x),
           "n_negative": int((x < 0).sum()), "n": len(x), "signflip_p": signflip(x) if len(x) <= 16 else None,
           "leave_one_out": {}}
    for i, k in enumerate(names):
        y = np.delete(x, i)
        ci = boot_mean(y)
        res["leave_one_out"][k] = {"mean": float(y.mean()), "ci95": ci,
            "rule_met_negative": bool(y.mean() <= -0.01 and ci[1] < 0),
            "signflip_p": signflip(y) if len(y) <= 16 else None}
    return res

out = {"source": str(ROOT), "p5_layout_contrast": {}, "e2_seed_structure": {}, "aitex_bank_seeds": {}}
md = ["# Unit-level, leave-one-out and bank-seed analyses (saved results only)\n"]

# 1. Protocol 5 primary and secondary detectors: R2 - R1 per unit
for ds in ["rawfabrid", "tsfabrics", "visa"]:
    a = json.load(open(ROOT / ds / "full/analysis.json"))
    for det in ["patchcore", "gauss", "dino"]:
        per = {u: v["ap"][f"{det}|R2"] - v["ap"][f"{det}|R1"] for u, v in a["units"].items()}
        blk = unit_block(per)
        out["p5_layout_contrast"][f"{ds}|{det}"] = blk
    # check against published primary estimate
    pub = a["primary"]["estimate"]; mine = out["p5_layout_contrast"][f"{ds}|patchcore"]["mean"]
    assert abs(pub - mine) < 1e-9, (ds, pub, mine)

md.append("## Protocol 5, R2 - R1 whole-frame pixel AP, unit by unit (primary WRN-50 PatchCore-style)\n")
md.append("Unit bootstrap = units resampled with equal weight. For VisA this is a SENSITIVITY analysis that treats the 12 categories as the resampled units; it is distinct from the paper's primary procedure, which resamples images within each fixed category. Estimates reproduce the published primary values exactly. 'rule criterion' = estimate <= -0.01 and interval upper end < 0.\n")
for ds in ["rawfabrid", "tsfabrics", "visa"]:
    b = out["p5_layout_contrast"][f"{ds}|patchcore"]
    md.append(f"\n### {ds}\n\nmean {b['mean']:+.4f}, unit-bootstrap 95% [{b['ci95_unit_bootstrap'][0]:+.4f}, {b['ci95_unit_bootstrap'][1]:+.4f}], negative in {b['n_negative']}/{b['n']}" + (f", sign-flip p = {b['signflip_p']:.3f}" if b['signflip_p'] is not None else "") + "\n")
    md.append("| unit | effect | mean without it | 95% without it | rule criterion (<= -0.01, CI < 0) without it |\n|---|---|---|---|---|")
    for u, e in b["per_unit"].items():
        l = b["leave_one_out"][u]
        md.append(f"| {u} | {e:+.4f} | {l['mean']:+.4f} | [{l['ci95'][0]:+.4f}, {l['ci95'][1]:+.4f}] | {'met' if l['rule_met_negative'] else 'NOT met'} |")

# 2. E2: seed structure
e2 = json.load(open(ROOT / "e2_bank_layout/full/analysis.json"))
seeds = ["s13017", "s13027", "s13037"]
defs = {"E_bank,full": ("Bfull_R1", "Btile_R1"), "E_bank,tile": ("Bfull_R2", "Btile_R2"),
        "E_layout,matched": ("Bfull_R1", "Btile_R2"), "E_layout,tilebank": ("Btile_R2", "Btile_R1")}
md.append("\n## E2: how much do the three bank seeds move each estimand?\n")
md.append("Seeds change window choice, vector sampling and the final subsample; the 80 source images per unit are fixed (seed 13018). The spread is therefore conditional on those source images and does not cover source-image selection; it is not a bound of any kind on full bank-construction variability.\n")
md.append("| dataset | family | estimand | mean | between-unit SD | mean within-unit seed SD | max seed range in any unit | CI units only | CI units + seeds (two-stage) |\n|---|---|---|---|---|---|---|---|---|")
for ds, r in e2["datasets"].items():
    for fam in ["D", "W"]:
        for name, (p, q) in defs.items():
            M = np.array([[r["ap"][u][f"{fam}_{p}_{s}"] - r["ap"][u][f"{fam}_{q}_{s}"] for s in seeds] for u in r["units"]])
            um = M.mean(1); sd_between = float(um.std(ddof=1)); sd_within = float(M.std(1, ddof=1).mean())
            rng = np.random.default_rng(SEED)
            two = []
            for _ in range(B):
                ui = rng.integers(0, M.shape[0], M.shape[0]); si = rng.integers(0, 3, (M.shape[0], 3))
                two.append(M[ui[:, None], si].mean())
            ci_two = [float(np.percentile(two, 2.5)), float(np.percentile(two, 97.5))]
            ci_u = boot_mean(um)
            key = f"{ds}|{'dino' if fam=='D' else 'wrn50'}|{name}"
            out["e2_seed_structure"][key] = {"mean": float(um.mean()), "sd_between_units": sd_between,
                "mean_sd_within_unit_seeds": sd_within, "max_seed_range": float((M.max(1) - M.min(1)).max()),
                "ci95_units": ci_u, "ci95_units_and_seeds": ci_two, "per_unit_per_seed": M.round(6).tolist(), "units": r["units"]}
            md.append(f"| {ds} | {'DINOv2' if fam=='D' else 'WRN-50'} | {name} | {um.mean():+.3f} | {sd_between:.3f} | {sd_within:.3f} | {(M.max(1)-M.min(1)).max():.3f} | [{ci_u[0]:+.3f}, {ci_u[1]:+.3f}] | [{ci_two[0]:+.3f}, {ci_two[1]:+.3f}] |")
md.append("\nFor VisA the paper's E2 intervals resample images within categories; the category bootstrap here is a separate sensitivity analysis. 'Two-stage' resamples units, then seeds within each unit (seeds are nested in units because each unit's banks are built for that unit). WRN-50 exceptions: within-unit seed SD is comparable to between-unit SD for several WRN-50 estimands, and the RAW-FABRID WRN-50 E_bank,full interval includes zero once seeds are resampled.\n")

# 3. AITEX three bank seeds (Protocol 5 primary pipeline, greedy coreset)
ai = json.load(open(ROOT / "aitex_seeds/analysis.json"))
md.append("\n## AITEX: Protocol 5 primary contrast under three coreset/sampling seeds\n\n| detector | seed | R1 | R2 | R2 - R1 | 95% (strip bootstrap, bank fixed) |\n|---|---|---|---|---|---|")
for k, v in ai.items():
    if not isinstance(v, dict) or "R2-R1" not in v: continue
    out["aitex_bank_seeds"][k] = v
    det, s = k.split("|")
    md.append(f"| {det} | {s} | {v['R1']:.4f} | {v['R2']:.4f} | {v['R2-R1']:+.5f} | [{v['R2-R1_ci95'][0]:+.4f}, {v['R2-R1_ci95'][1]:+.4f}] |")

(OUT / "unit_and_seed_analysis.json").write_text(json.dumps(out, indent=1))
(OUT / "unit_and_seed_analysis.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
