"""Step 3b: extra tuning where Step 3's best values sat at the edge of the grid.

Validation split only; the test set is never touched.
  * no noise : learning rate 5 (Step 3 best was 10, the smallest tried)
  * Gaussian : L2 clip 3 and 4 (Step 3 best was 2.0, the largest tried)
  * Laplace  : 10 and 20 rounds x 1 step (Step 3 best was 30 x 1, the fewest tried)
Results: results_isic/tuning_extra.json
"""
import json
import os
import sys

from isic.federated import DEFAULTS, load_features, run

FEATURES = sys.argv[1]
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
    json.dump(log, open(os.path.join(OUT, "tuning_extra.json"), "w"), indent=1)


go(name="C_lr5.0", lr=5.0)
for lr in [5.0, 10.0]:
    for c in [3.0, 4.0]:
        go(name=f"C_gaussian_T100E5_c{c}_lr{lr}", mechanism="gaussian", epsilon=5.0,
           lr=lr, rounds=100, local_epochs=5, clip_l2=c)
    for T in [10, 20]:
        for c in [25.0, 50.0]:
            go(name=f"C_laplace_T{T}E1_c{c}_lr{lr}", mechanism="laplace", epsilon=5.0,
               lr=lr, rounds=T, local_epochs=1, clip_l1=c)
print("done")
