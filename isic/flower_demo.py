"""v3 deployment test with Flower: 6 hospital processes + 1 server over gRPC.

The same training as federated_v3.py (ConvNeXt 8-view features, Gaussian DP
with Poisson-sampled mini-batches, quantized uploads), but every hospital is a
SEPARATE process that talks to a Flower server over the network (gRPC on
localhost). Clipping and noise happen inside each hospital process, so the
server only ever receives already-private, quantized model updates.

Measured: bytes actually sent per round (serialized tensors), seconds per
round, and final test balanced accuracy (server-side evaluation).

    python -m isic.flower_demo run FEATURES.npz --tuning results_isic/v3/tuning_v3.json \
        --quant fp32 --out /kaggle/working/v3_flower/flower_fp32.json
(starts the server and the 6 hospital processes itself)
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

PORT = "127.0.0.1:8080"


def import_flwr():
    """Import Flower without TensorFlow.

    Flower imports TensorFlow only for optional TensorBoard logging, which we do
    not use. On Kaggle, the preinstalled TensorFlow needs a newer protobuf than
    Flower 1.11 allows, and importing it crashes. Marking it as missing makes
    Flower skip it (it catches ModuleNotFoundError).
    """
    sys.modules.setdefault("tensorflow", None)
    import flwr as fl
    return fl


# ------------------------------------------------------- wire format ---
def encode(W, bits, rng):
    """Stochastic uniform quantization to `bits`, sent as small integers + one scale per class."""
    if bits >= 32:
        return [W.astype(np.float32)]
    qmax = 2 ** (bits - 1) - 1
    alpha = (np.abs(W).max(axis=0, keepdims=True) + 1e-12).astype(np.float32)
    y = W * (qmax / alpha)
    low = np.floor(y)
    q = np.clip(low + (rng.random(y.shape) < (y - low)), -qmax, qmax)
    dtype = np.int8 if bits <= 8 else np.int16 if bits <= 16 else np.int32
    return [q.astype(dtype), alpha, np.array([bits], dtype=np.int32)]


def decode(arrays):
    if len(arrays) == 1:
        return arrays[0].astype(np.float32)
    q, alpha, bits = arrays
    qmax = 2 ** (int(bits[0]) - 1) - 1
    return (q.astype(np.float32) * alpha / qmax).astype(np.float32)


# ------------------------------------------------------------ settings ---
def settings(tuning_path, mech_key):
    from isic.run_final_v3 import KEEP
    rows = json.load(open(tuning_path))
    mech, eps = ("none", float("inf")) if mech_key == "none" else ("gaussian", float(mech_key.split("eps")[1]))
    sel = [r for r in rows if r["config"]["mechanism"] == mech and (mech == "none" or r["config"]["epsilon"] == eps)]
    best = max(sel, key=lambda r: r["val_bacc_last20pct"])
    return dict({k: best["config"][k] for k in KEEP}, mechanism=mech, epsilon=eps)


# -------------------------------------------------------------- client ---
def client_main(args):
    fl = import_flwr()
    from isic.federated import bits_for, class_weights, importance
    from isic.federated_v3 import DEFAULTS, clipped_grad_sum, load_views
    from isic.privacy_v3 import calibrate

    st = json.loads(args.settings)
    clients, _, _ = load_views(args.features, val_frac=0.0)
    X, y, Gx = clients[args.hospital]
    sizes = [len(c[1]) for c in clients]
    del clients
    n = len(y)
    cw = class_weights(y, DEFAULTS["cw_cap"])
    nu = importance(y, n, max(sizes), DEFAULTS["lambda_h"])
    T, E, q = st["rounds"], st["local_epochs"], st["q"] if st["mechanism"] == "gaussian" else 1.0
    clip = st["clip_l2"] if st["mechanism"] == "gaussian" else float("inf")
    sigma = 0.0 if st["mechanism"] == "none" else calibrate("gaussian", st["epsilon"], T * E, DEFAULTS["delta"], q)
    rng = np.random.default_rng(1000 * args.seed + args.hospital)

    class Hospital(fl.client.NumPyClient):
        def fit(self, parameters, config):
            t0 = time.time()
            t = int(config["round"])
            Wi = decode(parameters)
            for _ in range(E):
                idx = np.where(rng.random(n) < q)[0] if q < 1.0 else None
                G, _ = clipped_grad_sum(Wi, X, y, Gx, idx, clip, "l2", cw)
                if sigma > 0:
                    G = G + rng.normal(0.0, sigma * clip, size=G.shape).astype(np.float32)
                Wi = Wi - st["lr"] * G / (q * n)
            b = bits_for(args.quant, t, T, nu)
            return encode(Wi, b, rng), n, {"bits": b, "train_seconds": time.time() - t0, "sigma": sigma}

    fl.client.start_client(server_address=PORT, client=Hospital().to_client())


# -------------------------------------------------------------- server ---
def server_main(args):
    fl = import_flwr()
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
    from isic.federated import K_CLASSES, bits_for, evaluate
    from isic.federated_v3 import load_views

    st = json.loads(args.settings)
    T = st["rounds"]
    _, _, test = load_views(args.features, val_frac=0.0)
    d = test[0].shape[1]
    rng = np.random.default_rng(args.seed)
    log = {"settings": st, "quant": args.quant, "rounds": []}

    class Strategy(fl.server.strategy.FedAvg):
        def configure_fit(self, server_round, parameters, client_manager):
            self._t0 = time.time()
            self._down = sum(len(t) for t in parameters.tensors)
            return [(c, fl.common.FitIns(parameters, {"round": server_round - 1}))
                    for c in client_manager.sample(6, min_num_clients=6)]

        def aggregate_fit(self, server_round, results, failures):
            if failures:
                raise RuntimeError(f"{len(failures)} hospital(s) failed in round {server_round}")
            tot = sum(r.num_examples for _, r in results)
            W = sum(r.num_examples / tot * decode(parameters_to_ndarrays(r.parameters)) for _, r in results)
            up = sum(sum(len(t) for t in r.parameters.tensors) for _, r in results)
            t = server_round - 1
            b_down = bits_for(args.quant if args.quant != "dynamic" else "cosine", t + 1, T, 1.0)
            rec = {"round": server_round, "seconds": time.time() - self._t0, "bytes_up": up,
                   "bytes_down": self._down * len(results),
                   "client_train_seconds": [r.metrics["train_seconds"] for _, r in results],
                   "up_bits": [r.metrics["bits"] for _, r in results]}
            if server_round % 10 == 0 or server_round == T:
                rec.update(evaluate(W, *test))
                print(f"round {server_round}: test bal. acc {100 * rec['bacc']:.2f}%  "
                      f"{rec['seconds']:.2f}s  up {up / 1024:.1f} KB", flush=True)
            log["rounds"].append(rec)
            return ndarrays_to_parameters(encode(W, b_down, rng)), {}

    strategy = Strategy(fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=6, min_available_clients=6,
                        initial_parameters=ndarrays_to_parameters([np.zeros((d, K_CLASSES), np.float32)]))
    t0 = time.time()
    fl.server.start_server(server_address=PORT, config=fl.server.ServerConfig(num_rounds=T), strategy=strategy)
    R = log["rounds"]
    log["summary"] = {
        "final_bacc": R[-1].get("bacc"), "final_acc": R[-1].get("acc"),
        "bacc_per_centre": R[-1].get("bacc_per_centre"),
        "total_MiB_up": sum(r["bytes_up"] for r in R) / 2 ** 20,
        "total_MiB_down": sum(r["bytes_down"] for r in R) / 2 ** 20,
        "KB_up_per_hospital_per_round": float(np.mean([r["bytes_up"] for r in R])) / 6 / 1024,
        "seconds_per_round": float(np.mean([r["seconds"] for r in R])),
        "client_train_seconds_per_round": float(np.mean([np.mean(r["client_train_seconds"]) for r in R])),
        "wall_seconds_total": time.time() - t0, "flwr_version": fl.__version__}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(log, open(args.out, "w"), indent=1)
    print("summary:", json.dumps(log["summary"]), flush=True)


# ----------------------------------------------------------------- run ---
def run_main(args):
    st = settings(args.tuning, args.setting)
    print("settings:", st, flush=True)
    common = ["--features", args.features, "--settings", json.dumps(st), "--quant", args.quant,
              "--seed", str(args.seed)]
    srv = subprocess.Popen([sys.executable, "-m", "isic.flower_demo", "server", *common, "--out", args.out])
    time.sleep(15)  # let the server start and load the test set
    cls = [subprocess.Popen([sys.executable, "-m", "isic.flower_demo", "client", *common,
                             "--hospital", str(k)]) for k in range(6)]
    rc = srv.wait()
    for c in cls:
        c.wait(timeout=120)
    if rc != 0:
        raise SystemExit(f"server exited with code {rc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["run", "server", "client"])
    ap.add_argument("features_pos", nargs="?")
    ap.add_argument("--features")
    ap.add_argument("--tuning")
    ap.add_argument("--setting", default="gaussian_eps5", help="none or gaussian_epsX")
    ap.add_argument("--settings")
    ap.add_argument("--quant", default="fp32")
    ap.add_argument("--hospital", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    args.features = args.features or args.features_pos
    {"run": run_main, "server": server_main, "client": client_main}[args.role](args)


if __name__ == "__main__":
    main()
