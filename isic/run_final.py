"""Step 4: final experiments on the TEST set, with the tuned settings.

Reads results_isic/tuning.json and results_isic/tuning_extra.json and picks,
for each mechanism, the setting with the highest validation balanced accuracy
(averaged over the last 20% of rounds). Then trains on each hospital's full
training data and evaluates on the official test split.

Experiments (5 seeds each):
  1. reference      : no noise, FP32
  2. privacy sweep  : Laplace and Gaussian at eps = 1, 2, 5, 10, 10000, FP32
  3. quantization   : INT8, Cosine, Dynamic for no noise, Gaussian eps=5,
                      Laplace eps=5 (FP32 versions come from 1 and 2)
Results: results_isic/final/*.json, then summarize.py makes the tables.
"""
import json
import os
import sys

from isic.federated import DEFAULTS, load_features, run

FEATURES = sys.argv[1]
SEEDS = [0, 1, 2, 3, 4]
EPS = [1.0, 2.0, 5.0, 10.0, 10000.0]
OUT = "results_isic/final"
os.makedirs(OUT, exist_ok=True)


def pick_best():
    rows = []
    for f in ["results_isic/tuning.json", "results_isic/tuning_extra.json"]:
        if os.path.exists(f):
            rows += json.load(open(f))
    best = {}
    for mech in ["none", "gaussian", "laplace"]:
        cand = [r for r in rows if r["config"]["mechanism"] == mech]
        b = max(cand, key=lambda r: r["val_bacc_last20pct"])
        keep = ["lr", "rounds", "local_epochs", "clip_l1", "clip_l2"]
        best[mech] = {k: b["config"][k] for k in keep}
        print(f"best {mech}: {best[mech]} (val bacc {b['val_bacc_last20pct']:.4f}, from {b['config']['name']})")
    json.dump(best, open("results_isic/final_settings.json", "w"), indent=1)
    return best


def main():
    best = pick_best()
    clients, _, test = load_features(FEATURES, val_frac=0.0)
    jobs = []
    for s in SEEDS:
        jobs.append(dict(name=f"none_fp32_s{s}", mechanism="none", quant="fp32", seed=s, **best["none"]))
        for mech in ["laplace", "gaussian"]:
            for e in EPS:
                jobs.append(dict(name=f"{mech}_eps{e:g}_fp32_s{s}", mechanism=mech, epsilon=e,
                                 quant="fp32", seed=s, **best[mech]))
        for q in ["int8", "cosine", "dynamic"]:
            jobs.append(dict(name=f"none_{q}_s{s}", mechanism="none", quant=q, seed=s, **best["none"]))
            for mech in ["laplace", "gaussian"]:
                jobs.append(dict(name=f"{mech}_eps5_{q}_s{s}", mechanism=mech, epsilon=5.0,
                                 quant=q, seed=s, **best[mech]))
    print(len(jobs), "runs", flush=True)
    for i, kw in enumerate(jobs):
        path = os.path.join(OUT, kw["name"] + ".json")
        if os.path.exists(path):  # resume after an interruption
            continue
        cfg = dict(DEFAULTS, **kw)
        cfg["eval_every"] = max(1, cfg["rounds"] // 20)
        res = run(cfg, clients, test, log=lambda m: print(f"[{i + 1}/{len(jobs)}] {m}", flush=True))
        json.dump(res, open(path, "w"), indent=1)
    print("all done")


if __name__ == "__main__":
    main()
