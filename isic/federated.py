"""Step 2: federated training on Fed-ISIC2019 features with DP and quantization.

Setting
  * 6 clients = the 6 real medical centres of Fed-ISIC2019, all in every round.
  * Model: multinomial logistic regression (1280 features -> 8 classes) on
    frozen EfficientNet-B0 features. Each feature vector is L2-normalised by
    its own client, so no statistics are shared.
  * Local training: E full-batch gradient steps per round with per-example
    clipping (L1 for Laplace, L2 for Gaussian) and noise added to the clipped
    gradient sum in every step (DP-SGD style, record-level DP per hospital).
  * Privacy: total (eps, delta) per client over the whole run (privacy.py).
  * Upload: the noisy local model, quantized to b bits with stochastic
    rounding (FP32 / INTk / Cosine / Dynamic, as in the base paper).
    Quantization happens after the noise, so it cannot weaken the DP guarantee.
  * Server: FedAvg weighted by client size.

Pure NumPy: runs on any CPU in seconds to minutes.
"""
import argparse
import json
import math
import os
import time

import numpy as np

from isic.privacy import calibrate, epsilon

K_CLASSES = 8


# ----------------------------------------------------------------- data ---
def load_features(path, val_frac=0.0, seed=0):
    d = np.load(path)

    def prep(X):
        X = X.astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return np.hstack([X, np.ones((len(X), 1), dtype=np.float32)])  # bias as last feature

    Xtr, ytr, ctr = prep(d["Xtr"]), d["ytr"], d["ctr"]
    Xte, yte, cte = prep(d["Xte"]), d["yte"], d["cte"]
    n_clients = int(ctr.max()) + 1
    rng = np.random.default_rng(seed)
    clients, val = [], ([], [], [])
    for k in range(n_clients):
        idx = np.where(ctr == k)[0]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        v, t = idx[:n_val], idx[n_val:]
        clients.append((Xtr[t], ytr[t]))
        val[0].append(Xtr[v]); val[1].append(ytr[v]); val[2].append(ctr[v])
    val = (np.vstack(val[0]), np.concatenate(val[1]), np.concatenate(val[2])) if val_frac > 0 else None
    return clients, val, (Xte, yte, cte)


# ---------------------------------------------------------------- model ---
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def class_weights(y, cap=10.0):
    """Inverse-frequency weights from one client's OWN label counts (nothing
    is shared). Classes absent at the client get weight 0. Weights are capped
    at `cap` and rescaled so the average example weight is 1."""
    counts = np.bincount(y, minlength=K_CLASSES).astype(float)
    present = counts > 0
    w = np.zeros(K_CLASSES)
    w[present] = len(y) / (present.sum() * counts[present])
    w = np.minimum(w, cap)
    w *= len(y) / (w[y].sum())
    return w.astype(np.float32)


def clipped_grad_sum(W, X, y, clip, norm, cw=None):
    """Sum over examples of per-example gradients, each clipped to `clip`.

    For softmax regression the per-example gradient is the outer product
    x_i (p_i - onehot_i)^T, so its norm factorises exactly:
      L2: ||x||_2 * ||e||_2      L1: ||x||_1 * ||e||_1
    which lets us clip without building per-example gradient matrices.
    """
    P = softmax(X @ W)
    E = P.copy()
    E[np.arange(len(y)), y] -= 1.0
    if cw is not None:
        E *= cw[y][:, None]
    if norm == "l2":
        g_norm = np.linalg.norm(X, axis=1) * np.linalg.norm(E, axis=1)
    else:
        g_norm = np.abs(X).sum(axis=1) * np.abs(E).sum(axis=1)
    if math.isfinite(clip):
        scale = np.minimum(1.0, clip / (g_norm + 1e-12))
        E = E * scale[:, None]
    return X.T @ E, g_norm


def evaluate(W, X, y, c=None):
    pred = (X @ W).argmax(axis=1)
    acc = float((pred == y).mean())
    recalls = [float((pred[y == k] == k).mean()) for k in range(K_CLASSES) if (y == k).any()]
    out = {"acc": acc, "bacc": float(np.mean(recalls))}
    if c is not None:  # mean balanced accuracy over centres (FLamby style)
        per = []
        for k in np.unique(c):
            m = c == k
            r = [float((pred[m][y[m] == j] == j).mean()) for j in range(K_CLASSES) if (y[m] == j).any()]
            per.append(float(np.mean(r)))
        out["bacc_centre_mean"] = float(np.mean(per))
        out["bacc_per_centre"] = per
    return out


# --------------------------------------------------------- quantization ---
def quantize(W, bits, rng):
    """Stochastic uniform quantization, one scale per output class (column)."""
    if bits >= 32:
        return W.copy()
    qmax = 2 ** (bits - 1) - 1
    alpha = np.abs(W).max(axis=0, keepdims=True) + 1e-12
    s = qmax / alpha
    y = W * s
    low = np.floor(y)
    q = low + (rng.random(y.shape) < (y - low))
    return (np.clip(q, -qmax, qmax) / s).astype(np.float32)


def cosine_bits(t, T, nu=1.0, bmin=8, bmax=32):
    return int(round(bmin + nu * (bmax - bmin) * (1 + math.cos(math.pi * t / T)) / 2))


def importance(y, n, n_max, lam_h):
    p = np.bincount(y, minlength=K_CLASSES) / len(y)
    p = p[p > 0]
    H = float(-(p * np.log2(p)).sum())
    return lam_h * H / math.log2(K_CLASSES) + (1 - lam_h) * n / n_max


def bits_for(scheme, t, T, nu):
    if scheme == "fp32":
        return 32
    if scheme.startswith("int"):
        return int(scheme[3:])
    if scheme == "cosine":
        return cosine_bits(t, T)
    if scheme == "dynamic":
        return cosine_bits(t, T, nu)
    raise ValueError(scheme)


# ------------------------------------------------------------- training ---
def run(cfg, clients, test, val=None, log=print):
    rng = np.random.default_rng(cfg["seed"])
    d = clients[0][0].shape[1]
    T, E, lr = cfg["rounds"], cfg["local_epochs"], cfg["lr"]
    mech = cfg["mechanism"]                       # none | laplace | gaussian
    norm = "l1" if mech == "laplace" else "l2"
    clip = cfg["clip_l1"] if mech == "laplace" else cfg["clip_l2"]
    if mech == "none":
        clip = cfg.get("clip_none", float("inf"))
    steps = T * E                                 # noisy steps per client
    sigma = 0.0 if mech == "none" else calibrate(mech, cfg["epsilon"], steps, cfg["delta"])
    eps_spent = 0.0 if mech == "none" else epsilon(mech, sigma, steps, cfg["delta"]) if sigma > 0 else float("inf")

    sizes = np.array([len(y) for _, y in clients], dtype=float)
    weights = sizes / sizes.sum()
    nus = [importance(y, len(y), sizes.max(), cfg["lambda_h"]) for _, y in clients]
    n_params = d * K_CLASSES
    n_scales = K_CLASSES

    cws = [class_weights(y, cfg["cw_cap"]) if cfg["class_weighted"] else None for _, y in clients]
    W = np.zeros((d, K_CLASSES), dtype=np.float32)
    history, total_bits = [], 0.0
    clip_frac = []
    t0 = time.time()
    for t in range(T):
        b_down = bits_for(cfg["quant"] if cfg["quant"] != "dynamic" else "cosine", t, T, 1.0)
        W_down = quantize(W, b_down, rng)
        new_W = np.zeros_like(W)
        up_bits = []
        for i, (X, y) in enumerate(clients):
            Wi = W_down.copy()
            for _ in range(E):
                G, g_norm = clipped_grad_sum(Wi, X, y, clip, norm, cws[i])
                if math.isfinite(clip):
                    clip_frac.append(float((g_norm > clip).mean()))
                if mech == "laplace":
                    G = G + rng.laplace(0.0, sigma * clip, size=G.shape).astype(np.float32)
                elif mech == "gaussian":
                    G = G + rng.normal(0.0, sigma * clip, size=G.shape).astype(np.float32)
                Wi = Wi - lr * G / len(y)
            b_up = bits_for(cfg["quant"], t, T, nus[i])
            up_bits.append(b_up)
            new_W += weights[i] * quantize(Wi, b_up, rng)
            total_bits += n_params * b_up + n_scales * 32
            total_bits += n_params * b_down + (n_scales * 32 if b_down < 32 else 0)
        W = new_W
        if t % cfg["eval_every"] == 0 or t == T - 1:
            rec = {"round": t, **evaluate(W, *test[:2]), "avg_up_bits": float(np.mean(up_bits))}
            if val is not None:
                rec["val_bacc"] = evaluate(W, *val[:2])["bacc"]
            history.append(rec)
    final = evaluate(W, *test)
    summary = {
        "final_acc": final["acc"], "final_bacc": final["bacc"],
        "final_bacc_centre_mean": final["bacc_centre_mean"],
        "bacc_per_centre": final["bacc_per_centre"],
        "best_bacc": max(h["bacc"] for h in history),
        "mean_bacc_last20pct": float(np.mean([h["bacc"] for h in history[int(0.8 * len(history)):]])),
        "sigma": sigma, "eps_spent": eps_spent, "steps": steps,
        "total_MiB": total_bits / 8 / 2 ** 20,
        "clip_fraction": float(np.mean(clip_frac)) if clip_frac else 0.0,
        "importance": nus, "seconds": time.time() - t0,
    }
    log(f"{cfg['name']}: bacc={summary['final_bacc']:.4f} acc={summary['final_acc']:.4f} "
        f"sigma={sigma:.3g} eps={eps_spent:.3g} traffic={summary['total_MiB']:.2f} MiB "
        f"({summary['seconds']:.0f}s)")
    return {"config": cfg, "summary": summary, "history": history}


DEFAULTS = dict(name="run", mechanism="none", epsilon=float("inf"), delta=1e-5,
                rounds=100, local_epochs=5, lr=2.0, clip_l1=8.0, clip_l2=1.0,
                quant="fp32", lambda_h=0.75, seed=0, eval_every=5,
                class_weighted=1, cw_cap=10.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="results_isic")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v) if not isinstance(v, float) else float, default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    clients, _, test = load_features(args.features)
    res = run(cfg, clients, test)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, cfg["name"] + ".json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
