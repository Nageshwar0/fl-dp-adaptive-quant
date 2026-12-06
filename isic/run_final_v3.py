"""v3 Step 4: final test-set runs with the best validation setting per (mechanism, eps).

5 seeds each (scope agreed 2026-12-06 to stay near the compute budget):
  * no noise; Gaussian at eps = 1, 2, 5, 10, 10000; Laplace at eps = 1, 2, 5, 10 (FP32)
  * quantization INT8 / Cosine / Dynamic for no noise and Gaussian at eps = 1, 5, 10
  Laplace at eps = 10000 and Laplace with quantization are left out of v3
  (very slow with 8 views; reported from v2 instead).
Resumable: finished runs are skipped.

    python -m isic.run_final_v3 FEATURES.npz --tuning .../tuning_v3.json --out-dir /kaggle/working/v3_step3
"""
import argparse
import json
import os

from isic.federated_v3 import DEFAULTS, load_views, run

SEEDS = [0, 1, 2, 3, 4]
EPS = {"gaussian": [1.0, 2.0, 5.0, 10.0, 10000.0], "laplace": [1.0, 2.0, 5.0, 10.0]}
EPS_QUANT = [1.0, 5.0, 10.0]          # Gaussian only
KEEP = ["lr", "rounds", "local_epochs", "clip_l1", "clip_l2", "q"]


def pick(rows):
    best = {}

    def b(sel):
        r = max(sel, key=lambda r: r["val_bacc_last20pct"])
        return {k: r["config"][k] for k in KEEP}, r["val_bacc_last20pct"]

    best["none"], v = b([r for r in rows if r["config"]["mechanism"] == "none"])
    print(f"best none: {best['none']} (val {100 * v:.2f}%)")
    for mech in ["laplace", "gaussian"]:
        for e in EPS[mech]:
            best[f"{mech}_eps{e:g}"], v = b([r for r in rows if r["config"]["mechanism"] == mech
                                             and r["config"]["epsilon"] == e])
            print(f"best {mech} eps={e:g}: {best[f'{mech}_eps{e:g}']} (val {100 * v:.2f}%)")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--tuning", required=True, nargs="+", help="one or more tuning_v3*.json files (merged)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="run only these seeds (to split the work over several Kaggle accounts)")
    args = ap.parse_args()
    runs_dir = os.path.join(args.out_dir, "final_v3")
    os.makedirs(runs_dir, exist_ok=True)
    rows = []
    for f in args.tuning:
        rows += json.load(open(f))
    rows = list({r["config"]["name"]: r for r in rows}.values())  # drop duplicates
    print(len(rows), "tuning runs found in", args.tuning)
    best = pick(rows)
    json.dump(best, open(os.path.join(args.out_dir, "final_v3_settings.json"), "w"), indent=1)

    clients, _, test = load_views(args.features, val_frac=0.0)
    jobs = []
    for s in args.seeds:
        jobs.append(dict(name=f"none_fp32_s{s}", mechanism="none", quant="fp32", seed=s, **best["none"]))
        for mech in ["laplace", "gaussian"]:
            for e in EPS[mech]:
                jobs.append(dict(name=f"{mech}_eps{e:g}_fp32_s{s}", mechanism=mech, epsilon=e,
                                 quant="fp32", seed=s, **best[f"{mech}_eps{e:g}"]))
        for qz in ["int8", "cosine", "dynamic"]:
            jobs.append(dict(name=f"none_{qz}_s{s}", mechanism="none", quant=qz, seed=s, **best["none"]))
            for e in EPS_QUANT:
                jobs.append(dict(name=f"gaussian_eps{e:g}_{qz}_s{s}", mechanism="gaussian", epsilon=e,
                                 quant=qz, seed=s, **best[f"gaussian_eps{e:g}"]))
    print(len(jobs), "runs", flush=True)
    for i, kw in enumerate(jobs):
        path = os.path.join(runs_dir, kw["name"] + ".json")
        if os.path.exists(path):
            continue
        cfg = dict(DEFAULTS, **kw)
        cfg["eval_every"] = max(1, cfg["rounds"] // 20)
        res = run(cfg, clients, test, log=lambda m: print(f"[{i + 1}/{len(jobs)}] {m}", flush=True))
        json.dump(res, open(path, "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
