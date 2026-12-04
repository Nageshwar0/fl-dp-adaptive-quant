"""Step 4b: final test-set runs with settings tuned PER privacy budget.

Picks, for every (mechanism, eps), the best setting in tuning_per_eps.json
(validation balanced accuracy, mean over the last 20% of rounds). The no-noise
reference uses the best no-noise setting from tuning.json / tuning_extra.json.
Same experiments as run_final.py, 5 seeds each. Results: results_isic/final_v2/
The first final run (results_isic/final/) is kept unchanged for the record.
"""
import json
import os
import sys

from isic.federated import DEFAULTS, load_features, run

FEATURES = sys.argv[1]
SEEDS = [0, 1, 2, 3, 4]
EPS = [1.0, 2.0, 5.0, 10.0, 10000.0]
KEEP = ["lr", "rounds", "local_epochs", "clip_l1", "clip_l2"]
OUT = "results_isic/final_v2"
os.makedirs(OUT, exist_ok=True)


def best_of(rows):
    b = max(rows, key=lambda r: r["val_bacc_last20pct"])
    return {k: b["config"][k] for k in KEEP}, b


def pick():
    rows0 = []
    for f in ["results_isic/tuning.json", "results_isic/tuning_extra.json"]:
        if os.path.exists(f):
            rows0 += json.load(open(f))
    best = {"none": best_of([r for r in rows0 if r["config"]["mechanism"] == "none"])[0]}
    rows = json.load(open("results_isic/tuning_per_eps.json"))
    for mech in ["laplace", "gaussian"]:
        for e in EPS:
            s, b = best_of([r for r in rows if r["config"]["mechanism"] == mech and r["config"]["epsilon"] == e])
            best[f"{mech}_eps{e:g}"] = s
            print(f"best {mech} eps={e:g}: {s} (val bacc {b['val_bacc_last20pct']:.4f})", flush=True)
    json.dump(best, open("results_isic/final_v2_settings.json", "w"), indent=1)
    return best


def main():
    best = pick()
    clients, _, test = load_features(FEATURES, val_frac=0.0)
    jobs = []
    for s in SEEDS:
        jobs.append(dict(name=f"none_fp32_s{s}", mechanism="none", quant="fp32", seed=s, **best["none"]))
        for mech in ["laplace", "gaussian"]:
            for e in EPS:
                jobs.append(dict(name=f"{mech}_eps{e:g}_fp32_s{s}", mechanism=mech, epsilon=e,
                                 quant="fp32", seed=s, **best[f"{mech}_eps{e:g}"]))
        for q in ["int8", "cosine", "dynamic"]:
            jobs.append(dict(name=f"none_{q}_s{s}", mechanism="none", quant=q, seed=s, **best["none"]))
            for mech in ["laplace", "gaussian"]:
                jobs.append(dict(name=f"{mech}_eps5_{q}_s{s}", mechanism=mech, epsilon=5.0,
                                 quant=q, seed=s, **best[f"{mech}_eps5"]))
    print(len(jobs), "runs", flush=True)
    for i, kw in enumerate(jobs):
        path = os.path.join(OUT, kw["name"] + ".json")
        if os.path.exists(path):
            continue
        cfg = dict(DEFAULTS, **kw)
        cfg["eval_every"] = max(1, cfg["rounds"] // 20)
        res = run(cfg, clients, test, log=lambda m: print(f"[{i + 1}/{len(jobs)}] {m}", flush=True))
        json.dump(res, open(path, "w"), indent=1)
    print("all done")


if __name__ == "__main__":
    main()
