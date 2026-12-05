"""v3 federated training: 8 augmented views per image, mini-batch Gaussian.

Changes from federated.py (v2), everything else is the same code:
  * Features: ConvNeXt-Base, 8 views per training image (flips / 90-degree
    rotations). Each image's gradient is the AVERAGE over its 8 views, and
    that average is clipped, so one image still changes the sum by at most C
    ("augmentation multiplicity", De et al. 2022). Evaluation uses view 0
    (the plain image) only.
  * Gaussian: Poisson-sampled mini-batches with rate q per step (standard
    DP-SGD), accounted with Opacus (privacy_v3.py). q = 1 gives v2's
    full-batch method.
  * Laplace and no noise: full batch, as in v2 (q = 1).
The model (softmax regression), class weights, FedAvg and the quantization
schemes are imported unchanged from federated.py.
"""
import math
import time

import numpy as np

from isic.federated import (K_CLASSES, bits_for, class_weights, evaluate, importance,
                            quantize, softmax)
from isic.privacy_v3 import calibrate, epsilon


# ----------------------------------------------------------------- data ---
def load_views(path, val_frac=0.0, seed=0):
    """Returns clients [(X (n,V,D+1), y, Gx (n,V,V))], val (X0, y, c), test (X0, y, c).

    Every view is L2-normalised by itself and gets a bias feature of 1, as in v2.
    The validation split uses the same seed and rule as v2 (10% per hospital).
    """
    d = np.load(path)

    def prep(X):
        X = X.astype(np.float32)
        X /= np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12
        return np.concatenate([X, np.ones(X.shape[:-1] + (1,), dtype=np.float32)], axis=-1)

    Xtr, ytr, ctr = prep(d["Xtr"]), d["ytr"], d["ctr"]
    Xte, yte, cte = prep(d["Xte"])[:, 0], d["yte"], d["cte"]
    rng = np.random.default_rng(seed)
    clients, val = [], ([], [], [])
    for k in range(int(ctr.max()) + 1):
        idx = np.where(ctr == k)[0]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        v, t = idx[:n_val], idx[n_val:]
        X = Xtr[t]
        clients.append((X, ytr[t], np.einsum("nvd,nud->nvu", X, X)))  # view Gram matrices
        val[0].append(Xtr[v][:, 0]); val[1].append(ytr[v]); val[2].append(ctr[v])
    val = (np.vstack(val[0]), np.concatenate(val[1]), np.concatenate(val[2])) if val_frac > 0 else None
    return clients, val, (Xte, yte, cte)


# ------------------------------------------------------------- gradient ---
def clipped_grad_sum(W, X, y, Gx, idx, clip, norm, cw=None, chunk=512):
    """Sum over the images in idx (None = all, full batch) of their view-averaged gradients, each clipped to `clip`.

    Image i's gradient is g_i = (1/V) sum_v x_iv e_iv^T with e_iv = w_y (p_iv - onehot_y).
      L2: ||g_i||^2 = (1/V^2) sum_{v,u} (x_iv . x_iu)(e_iv . e_iu)   (exact, via Gram matrices)
      L1: computed explicitly, in chunks.
    """
    D = W.shape[0]
    G = np.zeros_like(W)
    norms = []
    full = idx is None                               # full batch: slices, no copies
    n = len(y) if full else len(idx)
    for s in range(0, n, chunk):
        j = slice(s, min(s + chunk, n)) if full else idx[s:s + chunk]
        Xb = X[j]                                    # (B, V, D)
        yj = y[j]
        B = Xb.shape[0]
        V = Xb.shape[1]
        E = softmax((Xb @ W).reshape(-1, K_CLASSES)).reshape(B, V, K_CLASSES)
        E[np.arange(B), :, yj] -= 1.0
        if cw is not None:
            E *= cw[yj][:, None, None]
        if norm == "l2":
            Ge = np.einsum("bvk,buk->bvu", E, E)
            g_norm = np.sqrt(np.maximum((Gx[j] * Ge).sum(axis=(1, 2)), 0.0)) / V
        else:
            g_norm = np.abs(np.einsum("bvd,bvk->bdk", Xb, E)).sum(axis=(1, 2)) / V
        if math.isfinite(clip):
            E = E * np.minimum(1.0, clip / (g_norm + 1e-12))[:, None, None]
        G += Xb.reshape(-1, D).T @ E.reshape(-1, K_CLASSES) / V
        norms.append(g_norm)
    return G, np.concatenate(norms) if norms else np.zeros(0)


# ------------------------------------------------------------- training ---
def run(cfg, clients, test, val=None, log=print):
    rng = np.random.default_rng(cfg["seed"])
    d = clients[0][0].shape[2]
    T, E, lr = cfg["rounds"], cfg["local_epochs"], cfg["lr"]
    mech = cfg["mechanism"]
    q = cfg["q"] if mech == "gaussian" else 1.0      # sampling rate per step
    norm = "l1" if mech == "laplace" else "l2"
    clip = {"laplace": cfg["clip_l1"], "gaussian": cfg["clip_l2"]}.get(mech, float("inf"))
    steps = T * E
    sigma = 0.0 if mech == "none" else calibrate(mech, cfg["epsilon"], steps, cfg["delta"], q)
    eps_spent = 0.0 if mech == "none" else epsilon(mech, sigma, steps, cfg["delta"], q)

    sizes = np.array([len(y) for _, y, _ in clients], dtype=float)
    weights = sizes / sizes.sum()
    nus = [importance(y, len(y), sizes.max(), cfg["lambda_h"]) for _, y, _ in clients]
    cws = [class_weights(y, cfg["cw_cap"]) if cfg["class_weighted"] else None for _, y, _ in clients]
    n_params, n_scales = d * K_CLASSES, K_CLASSES
    W = np.zeros((d, K_CLASSES), dtype=np.float32)
    history, total_bits, clip_frac, batch = [], 0.0, [], []
    t0 = time.time()
    for t in range(T):
        b_down = bits_for(cfg["quant"] if cfg["quant"] != "dynamic" else "cosine", t, T, 1.0)
        W_down = quantize(W, b_down, rng)
        new_W = np.zeros_like(W)
        up_bits = []
        for i, (X, y, Gx) in enumerate(clients):
            n = len(y)
            Wi = W_down.copy()
            for _ in range(E):
                idx = np.where(rng.random(n) < q)[0] if q < 1.0 else None
                batch.append(n if idx is None else len(idx))
                G, g_norm = clipped_grad_sum(Wi, X, y, Gx, idx, clip, norm, cws[i])
                if math.isfinite(clip) and len(g_norm):
                    clip_frac.append(float((g_norm > clip).mean()))
                if mech == "laplace":
                    G = G + rng.laplace(0.0, sigma * clip, size=G.shape).astype(np.float32)
                elif mech == "gaussian":
                    G = G + rng.normal(0.0, sigma * clip, size=G.shape).astype(np.float32)
                Wi = Wi - lr * G / (q * n)           # divide by the EXPECTED batch size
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
        "final_bacc_centre_mean": final["bacc_centre_mean"], "bacc_per_centre": final["bacc_per_centre"],
        "best_bacc": max(h["bacc"] for h in history),
        "mean_bacc_last20pct": float(np.mean([h["bacc"] for h in history[int(0.8 * len(history)):]])),
        "sigma": sigma, "eps_spent": eps_spent, "steps": steps, "q": q,
        "mean_batch": float(np.mean(batch)), "total_MiB": total_bits / 8 / 2 ** 20,
        "clip_fraction": float(np.mean(clip_frac)) if clip_frac else 0.0,
        "importance": nus, "seconds": time.time() - t0,
    }
    log(f"{cfg['name']}: bacc={summary['final_bacc']:.4f} acc={summary['final_acc']:.4f} "
        f"sigma={sigma:.3g} eps={eps_spent:.3g} q={q:g} traffic={summary['total_MiB']:.2f} MiB "
        f"({summary['seconds']:.0f}s)")
    return {"config": cfg, "summary": summary, "history": history}


DEFAULTS = dict(name="run", mechanism="none", epsilon=float("inf"), delta=1e-5,
                rounds=100, local_epochs=5, lr=5.0, clip_l1=25.0, clip_l2=4.0, q=1.0,
                quant="fp32", lambda_h=0.75, seed=0, eval_every=5,
                class_weighted=1, cw_cap=10.0)
