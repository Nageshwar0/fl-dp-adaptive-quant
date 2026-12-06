"""v3 Step 3: tune every (mechanism, eps) on the validation split (test set untouched).

Same rule as v2: score = validation balanced accuracy, mean over the last 20%
of rounds. Gaussian now also tunes the sampling rate q (q = 1 is v2's full
batch, kept in the grid as a direct comparison). Resumable.

    python -m isic.tune_v3 FEATURES.npz --out /kaggle/working/v3_step3/tuning_v3.json
"""
import argparse
import json
import os

from isic.federated_v3 import DEFAULTS, load_views, run

EPS = [1.0, 2.0, 5.0, 10.0, 10000.0]


def jobs():
    out = []
    for lr in [5.0, 10.0, 20.0]:
        out.append(dict(name=f"T_none_lr{lr:g}", mechanism="none", lr=lr, rounds=100, local_epochs=5))
    for eps in EPS:
        for lr in [5.0, 10.0]:
            for c in [2.0, 4.0, 8.0]:
                # q = 1 (v2's full batch) only at eps = 5, as a direct comparison
                for q, E in [(0.05, 10), (0.1, 5), (0.25, 5)] + ([(1.0, 5)] if eps == 5.0 else []):
                    out.append(dict(name=f"T_gaussian_eps{eps:g}_lr{lr:g}_c{c:g}_q{q:g}_E{E}",
                                    mechanism="gaussian", epsilon=eps, lr=lr, clip_l2=c, q=q,
                                    rounds=100, local_epochs=E))
            scheds = [(30, 1), (50, 2)] + ([(100, 5)] if eps > 100 else [])
            for c in [25.0, 50.0] + ([100.0] if eps > 100 else []):
                for T, E in scheds:
                    out.append(dict(name=f"T_laplace_eps{eps:g}_lr{lr:g}_c{c:g}_T{T}E{E}",
                                    mechanism="laplace", epsilon=eps, lr=lr, clip_l1=c,
                                    rounds=T, local_epochs=E))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                    help="run only jobs FIRST..LAST (1-based, as numbered in the log), e.g. 132 149")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    clients, val, _ = load_views(args.features, val_frac=0.1, seed=0)
    log = json.load(open(args.out)) if os.path.exists(args.out) else []
    done = {r["config"]["name"] for r in log}
    js = jobs()
    print(len(js), "tuning runs", flush=True)
    for i, kw in enumerate(js):
        if kw["name"] in done:
            continue
        if args.jobs and not (args.jobs[0] <= i + 1 <= args.jobs[1]):
            continue
        cfg = dict(DEFAULTS, **kw)
        cfg["eval_every"] = max(1, cfg["rounds"] // 20)
        s = run(cfg, clients, val, log=lambda m: print(f"[{i + 1}/{len(js)}] {m}", flush=True))["summary"]
        log.append({"config": cfg, "val_bacc_last20pct": s["mean_bacc_last20pct"], "val_bacc": s["final_bacc"],
                    "val_acc": s["final_acc"], "clip_fraction": s["clip_fraction"], "sigma": s["sigma"],
                    "eps_spent": s["eps_spent"], "seconds": s["seconds"]})
        json.dump(log, open(args.out, "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
