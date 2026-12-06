"""v3 baselines: does joining the federation help each hospital?

Two standard comparisons for federated learning (also reported by FLamby):
  local   each hospital trains a model on ITS OWN images only, evaluated on
          its own test images (what a hospital can do today, alone)
  pooled  all training images in one place (upper bound; privacy law usually
          forbids this)
Same ConvNeXt-Base 8-view features, model, class weights and training code as
the federated v3 runs (federated_v3.run with one client). Settings: no noise
and Gaussian at eps = 1, 5, 10 (Poisson-sampled mini-batches, Opacus
accountant; record-level DP for the hospital's / the pool's own data).

Each part tunes on the validation split (same 10% per hospital as v3; local
models are scored on their own hospital's validation images), then runs the
best setting on the test set with 5 seeds. Resumable.

    python -m isic.baselines_v3 FEATURES.npz --out-dir /kaggle/working/v3_baselines --part local pooled
"""
import argparse
import json
import os

import numpy as np

from isic.federated_v3 import DEFAULTS, load_views, run

SEEDS = [0, 1, 2, 3, 4]
EPS = [1.0, 5.0, 10.0]
KEEP = ["lr", "rounds", "local_epochs", "clip_l2", "q"]


def grid():
    out = [dict(tag="none_lr10", mechanism="none", lr=10.0), dict(tag="none_lr20", mechanism="none", lr=20.0)]
    for e in EPS:
        for lr in [5.0, 10.0]:
            for c in [2.0, 4.0, 8.0]:
                for q in [0.1, 0.25]:
                    out.append(dict(tag=f"gaussian_eps{e:g}_lr{lr:g}_c{c:g}_q{q:g}", mechanism="gaussian",
                                    epsilon=e, lr=lr, clip_l2=c, q=q))
    return out


def subset(data, k):
    X, y, c = data
    m = c == k
    return X[m], y[m], c[m]


def setting_key(g):
    return "none" if g["mechanism"] == "none" else f"gaussian_eps{g['epsilon']:g}"


def tune(name, clients, val, path):
    log = json.load(open(path)) if os.path.exists(path) else []
    done = {r["config"]["name"] for r in log}
    G = grid()
    for i, g in enumerate(G):
        g = dict(g)
        cfg = dict(DEFAULTS, name=f"{name}_{g.pop('tag')}", rounds=100, local_epochs=5)
        cfg.update(g)
        if cfg["name"] in done:
            continue
        cfg["eval_every"] = 5
        s = run(cfg, clients, val, log=lambda m: print(f"  [tune {name} {i + 1}/{len(G)}] {m}", flush=True))["summary"]
        log.append({"config": cfg, "setting": setting_key(cfg), "val_bacc_last20pct": s["mean_bacc_last20pct"]})
        json.dump(log, open(path, "w"), indent=1)
    best = {}
    for key in ["none"] + [f"gaussian_eps{e:g}" for e in EPS]:
        r = max((r for r in log if r["setting"] == key), key=lambda r: r["val_bacc_last20pct"])
        best[key] = {k: r["config"][k] for k in KEEP} | {"val": r["val_bacc_last20pct"]}
    return best


def final(name, best, clients, test, runs_dir):
    for key, st in best.items():
        st = {k: v for k, v in st.items() if k != "val"}
        mech = "none" if key == "none" else "gaussian"
        eps = float("inf") if key == "none" else float(key.split("eps")[1])
        for s in SEEDS:
            path = os.path.join(runs_dir, f"{name}_{key}_s{s}.json")
            if os.path.exists(path):
                continue
            cfg = dict(DEFAULTS, name=f"{name}_{key}_s{s}", mechanism=mech, epsilon=eps, seed=s, **st)
            res = run(cfg, clients, test, log=lambda m: print(f"  [final] {m}", flush=True))
            json.dump(res, open(path, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--part", nargs="+", default=["local", "pooled"], choices=["local", "pooled"])
    args = ap.parse_args()
    runs_dir = os.path.join(args.out_dir, "final_baselines")
    os.makedirs(runs_dir, exist_ok=True)

    clients, val, _ = load_views(args.features, val_frac=0.1, seed=0)
    settings = {}
    if "local" in args.part:
        for k, cl in enumerate(clients):
            print(f"=== local, hospital {k}: {len(cl[1])} training images ===", flush=True)
            settings[f"local_h{k}"] = tune(f"local_h{k}", [cl], subset(val, k),
                                           os.path.join(args.out_dir, f"tuning_local_h{k}.json"))
    if "pooled" in args.part:
        X = np.concatenate([c[0] for c in clients]); y = np.concatenate([c[1] for c in clients])
        Gx = np.concatenate([c[2] for c in clients])
        print(f"=== pooled: {len(y)} training images ===", flush=True)
        settings["pooled"] = tune("pooled", [(X, y, Gx)], val, os.path.join(args.out_dir, "tuning_pooled.json"))
        del X, y, Gx
    json.dump(settings, open(os.path.join(args.out_dir, "baseline_settings_" + "_".join(args.part) + ".json"), "w"),
              indent=1)

    # final test runs: tuned without the validation split, so retrain on all training images
    clients, _, test = load_views(args.features, val_frac=0.0)
    if "local" in args.part:
        for k, cl in enumerate(clients):
            print(f"=== final local, hospital {k} ===", flush=True)
            final(f"local_h{k}", settings[f"local_h{k}"], [cl], subset(test, k), runs_dir)
    if "pooled" in args.part:
        X = np.concatenate([c[0] for c in clients]); y = np.concatenate([c[1] for c in clients])
        Gx = np.concatenate([c[2] for c in clients])
        print("=== final pooled ===", flush=True)
        final("pooled", settings["pooled"], [(X, y, Gx)], test, runs_dir)

    # summary: each hospital's own test balanced accuracy (%), mean +- std over seeds
    def load(prefix):
        out = []
        for s in SEEDS:
            p = os.path.join(runs_dir, f"{prefix}_s{s}.json")
            if os.path.exists(p):
                out.append(json.load(open(p))["summary"])
        return out

    keys = ["none"] + [f"gaussian_eps{e:g}" for e in EPS]
    L = ["# Baselines (test set, balanced accuracy %, each hospital's own test images)", "",
         "| Hospital | " + " | ".join(f"local {k}" for k in keys) + " | " + " | ".join(f"pooled {k}" for k in keys) + " |",
         "|---|" + "---|" * (2 * len(keys))]
    for h in range(len(clients)):
        cells = []
        for k in keys:
            v = [100 * r["final_bacc"] for r in load(f"local_h{h}_{k}")]
            cells.append(f"{np.mean(v):.1f} ± {np.std(v):.1f}" if v else "–")
        for k in keys:
            v = [100 * r["bacc_per_centre"][h] for r in load(f"pooled_{k}")]
            cells.append(f"{np.mean(v):.1f} ± {np.std(v):.1f}" if v else "–")
        L.append(f"| {h} | " + " | ".join(cells) + " |")
    L += ["", "Pooled, all test images: " + ", ".join(
        f"{k} {np.mean([100 * r['final_bacc'] for r in load(f'pooled_{k}')]):.2f}%" for k in keys if load(f"pooled_{k}"))]
    path = os.path.join(args.out_dir, "summary_baselines_" + "_".join(args.part) + ".md")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
