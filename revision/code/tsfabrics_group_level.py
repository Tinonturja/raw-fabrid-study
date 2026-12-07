"""TSFabrics Protocol 5 contrast aggregated to condition groups (texture x speed x illumination), from saved per-cluster AP."""
import json, pathlib, itertools, numpy as np
FP = pathlib.Path(__file__).resolve().parents[2] / "Final Package"
a = json.load(open(FP / "repository/study/results_p5/tsfabrics/full/analysis.json"))
G = {"C1": "G1", "C4": "G1", "C5": "G1", "C2": "G2", "C6": "G4", "C7": "G4", "C9": "G6"}
out = {}
for det in ["patchcore", "gauss", "dino"]:
    per = {u: v["ap"][f"{det}|R2"] - v["ap"][f"{det}|R1"] for u, v in a["units"].items()}
    grp = {}
    for u, e in per.items(): grp.setdefault(G[u], []).append(e)
    gm = {g: float(np.mean(v)) for g, v in sorted(grp.items())}
    x = np.array(list(gm.values()))
    s = np.array(list(itertools.product([1, -1], repeat=len(x))))
    p = float(np.mean(np.abs((s * x).mean(1)) >= abs(x.mean()) - 1e-15))
    out[det] = {"per_cluster": per, "per_group_mean_of_clusters": gm, "equal_group_mean": float(x.mean()),
                "groups_negative": int((x < 0).sum()), "n_groups": len(x), "signflip_p_groups": p,
                "note": "4 groups: smallest attainable two-sided sign-flip p is 2/16 = 0.125"}
pathlib.Path(__file__).resolve().parents[1].joinpath("analysis/tsfabrics_group_level.json").write_text(json.dumps(out, indent=1))
for d, v in out.items(): print(d, {k: round(x, 4) for k, x in v["per_group_mean_of_clusters"].items()}, round(v["equal_group_mean"], 4), v["groups_negative"], "/4 p=", v["signflip_p_groups"])
