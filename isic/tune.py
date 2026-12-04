"""Step 3: tune the learning rate, clipping bound and number of noisy steps.

Uses ONLY a 10% validation split taken from each hospital's training data.
The test set is never touched here. Results: results_isic/tuning.json

Run on Kaggle (CPU is enough):
    python -m isic.tune /kaggle/input/<your-dataset>/isic_features.npz
"""
import json
import os
import sys

from isic.federated import DEFAULTS, load_features, run

FEATURES = sys.argv[1] if len(sys.argv) > 1 else "isic_features.npz"
OUT = "results_isic"
os.makedirs(OUT, exist_ok=True)
clients, val, _ = load_features(FEATURES, val_frac=0.1, seed=0)
log = []


def go(**kw):
    cfg = dict(DEFAULTS, **kw)
    cfg["eval_every"] = max(1, cfg["rounds"] // 20)
    s = run(cfg, clients, val, log=lambda m: print(m, flush=True))["summary"]
    log.append({"config": cfg, "val_bacc": s["final_bacc"], "val_acc": s["final_acc"],
                "val_bacc_last20pct": s["mean_bacc_last20pct"],
                "clip_fraction": s["clip_fraction"]})
    json.dump(log, open(os.path.join(OUT, "tuning.json"), "w"), indent=1)
    return s["mean_bacc_last20pct"]


# Phase A: learning rate, no noise
scores = {lr: go(name=f"A_lr{lr}", lr=lr) for lr in [10.0, 20.0, 50.0]}
best_lr = max(scores, key=scores.get)
print("BEST LR", best_lr, scores, flush=True)

# Phase B: rounds x local steps and clipping bound, at eps = 5
best = {}
for mech, key, grid in [("gaussian", "clip_l2", [0.5, 1.0, 2.0]),
                        ("laplace", "clip_l1", [6.0, 25.0, 50.0])]:
    sc = {}
    for T, E in [(100, 5), (50, 2), (30, 1)]:
        for c in grid:
            sc[(T, E, c)] = go(name=f"B_{mech}_T{T}E{E}_c{c}", mechanism=mech, epsilon=5.0,
                               lr=best_lr, rounds=T, local_epochs=E, **{key: c})
    best[mech] = max(sc, key=sc.get)
    print("BEST", mech, "rounds, local epochs, clip =", best[mech], flush=True)

json.dump({"lr": best_lr, **{m: list(v) for m, v in best.items()}},
          open(os.path.join(OUT, "best_settings.json"), "w"), indent=1)
print("saved", os.path.join(OUT, "best_settings.json"))
