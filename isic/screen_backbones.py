"""v3 Step 1b: compare backbones on the validation split (test set untouched).

For each features file: no noise (2 runs), Gaussian eps=5 (6 runs) and
Laplace eps=5 (1 run, the v2 best setting), all with the v2 training code.
The backbone with the best Gaussian eps=5 score is picked for the rest of v3.

    python -m isic.screen_backbones --out /kaggle/working/v3_step1/screening.json \
        b0=/kaggle/input/.../isic_features.npz convnext_base=.../convnext_base.npz ...
"""
import argparse
import json
import os

from isic.federated import DEFAULTS, load_features, run

GRID = [dict(tag="none_lr5", mechanism="none", lr=5.0),
        dict(tag="none_lr10", mechanism="none", lr=10.0)]
for lr in [5.0, 10.0]:
    for c in [2.0, 4.0, 8.0]:
        GRID.append(dict(tag=f"gauss5_lr{lr:g}_c{c:g}", mechanism="gaussian", epsilon=5.0, lr=lr, clip_l2=c))
GRID.append(dict(tag="laplace5_v2best", mechanism="laplace", epsilon=5.0, lr=10.0,
                 rounds=30, local_epochs=1, clip_l1=25.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("features", nargs="+", help="name=path.npz")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    log = json.load(open(args.out)) if os.path.exists(args.out) else []
    done = {r["config"]["name"] for r in log}

    for item in args.features:
        bb, path = item.split("=", 1)
        clients, val, _ = load_features(path, val_frac=0.1, seed=0)
        print(f"{bb}: {clients[0][0].shape[1] - 1} features", flush=True)
        for g in GRID:
            g = dict(g)
            name = f"S_{bb}_{g.pop('tag')}"
            if name in done:
                continue
            cfg = dict(DEFAULTS, name=name, rounds=100, local_epochs=5)
            cfg.update(g)  # the Laplace entry overrides rounds/local_epochs
            cfg["eval_every"] = max(1, cfg["rounds"] // 20)
            s = run(cfg, clients, val, log=lambda m: None)["summary"]
            log.append({"backbone": bb, "config": cfg, "val_bacc_last20pct": s["mean_bacc_last20pct"],
                        "val_bacc": s["final_bacc"], "val_acc": s["final_acc"], "seconds": s["seconds"]})
            json.dump(log, open(args.out, "w"), indent=1)
            print(f"  {name}: val bal. acc {100 * s['mean_bacc_last20pct']:.2f}%  ({s['seconds']:.0f}s)", flush=True)

    print("\n=== best per backbone (validation balanced accuracy, %) ===")
    for bb in dict.fromkeys(r["backbone"] for r in log):
        rs = [r for r in log if r["backbone"] == bb]
        best = lambda m: max((r for r in rs if r["config"]["mechanism"] == m),
                             key=lambda r: r["val_bacc_last20pct"])
        n, g, l = best("none"), best("gaussian"), best("laplace")
        print(f"{bb:15s} no noise {100 * n['val_bacc_last20pct']:5.2f}   gaussian eps5 "
              f"{100 * g['val_bacc_last20pct']:5.2f} ({g['config']['name']})   laplace eps5 "
              f"{100 * l['val_bacc_last20pct']:5.2f}")


if __name__ == "__main__":
    main()
