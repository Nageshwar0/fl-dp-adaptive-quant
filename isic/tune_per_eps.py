"""Step 3c: tune the settings separately for every privacy budget.

Round 1 tuned only at eps = 5, which held both mechanisms back at large eps.
Here every (mechanism, eps) pair gets its own best learning rate, schedule
(rounds x local steps) and clipping bound. Validation split only; the test set
is never touched. Results: results_isic/tuning_per_eps.json
"""
import json
import os
import sys

from isic.federated import DEFAULTS, load_features, run

FEATURES = sys.argv[1]
OUT = "results_isic"
os.makedirs(OUT, exist_ok=True)
PATH = os.path.join(OUT, "tuning_per_eps.json")
clients, val, _ = load_features(FEATURES, val_frac=0.1, seed=0)
log = json.load(open(PATH)) if os.path.exists(PATH) else []
done = {r["config"]["name"] for r in log}

GRID = {
    "gaussian": dict(key="clip_l2", clips=[2.0, 4.0, 8.0], schedules=[(100, 5), (50, 2)]),
    "laplace": dict(key="clip_l1", clips=[25.0, 50.0, 100.0], schedules=[(100, 5), (50, 2), (30, 1)]),
}
jobs = []
for mech, g in GRID.items():
    for eps in [1.0, 2.0, 5.0, 10.0, 10000.0]:
        for lr in [5.0, 10.0]:
            for T, E in g["schedules"]:
                for c in g["clips"]:
                    jobs.append(dict(name=f"P_{mech}_eps{eps:g}_lr{lr:g}_T{T}E{E}_c{c:g}", mechanism=mech,
                                     epsilon=eps, lr=lr, rounds=T, local_epochs=E, **{g["key"]: c}))
print(len(jobs), "tuning runs", flush=True)
for i, kw in enumerate(jobs):
    if kw["name"] in done:  # resume after an interruption
        continue
    cfg = dict(DEFAULTS, **kw)
    cfg["eval_every"] = max(1, cfg["rounds"] // 20)
    s = run(cfg, clients, val, log=lambda m: print(f"[{i + 1}/{len(jobs)}] {m}", flush=True))["summary"]
    log.append({"config": cfg, "val_bacc": s["final_bacc"], "val_acc": s["final_acc"],
                "val_bacc_last20pct": s["mean_bacc_last20pct"], "clip_fraction": s["clip_fraction"]})
    json.dump(log, open(PATH, "w"), indent=1)
print("done")
