"""v3: tables from the final runs (mean +- std over seeds).

    python -m isic.summarize_v3 --out-dir /kaggle/working/v3_step4
reads OUT_DIR/final_v3/*.json, writes OUT_DIR/summary_final_v3.md
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(args.out_dir, "final_v3", "*.json")):
        r = json.load(open(f))
        runs[r["config"]["name"].rsplit("_s", 1)[0]].append(r["summary"])

    def ms(key, field, scale=100.0):
        v = [scale * s[field] for s in runs.get(key, [])]
        return f"{np.mean(v):.2f} ± {np.std(v):.2f} (n={len(v)})" if v else "–"

    L = ["# Fed-ISIC2019 v3 results (test set, mean ± std over seeds)", "",
         "ConvNeXt-Base features, 8 augmented views, Gaussian with Poisson-sampled mini-batches.", "",
         "## Laplace vs Gaussian (FP32), balanced accuracy (%) and accuracy (%)", "",
         "| ε | Laplace bal. acc. | Gaussian bal. acc. | Laplace acc. | Gaussian acc. |",
         "|---|---|---|---|---|",
         f"| no noise | {ms('none_fp32', 'final_bacc')} | (same) | {ms('none_fp32', 'final_acc')} | (same) |"]
    for e in ["1", "2", "5", "10", "10000"]:
        L.append(f"| {e} | {ms(f'laplace_eps{e}_fp32', 'final_bacc')} | {ms(f'gaussian_eps{e}_fp32', 'final_bacc')} | "
                 f"{ms(f'laplace_eps{e}_fp32', 'final_acc')} | {ms(f'gaussian_eps{e}_fp32', 'final_acc')} |")
    L += ["", "## Settings used (from final_v3_settings.json)", ""]
    sp = os.path.join(args.out_dir, "final_v3_settings.json")
    if os.path.exists(sp):
        for k, v in json.load(open(sp)).items():
            L.append(f"- {k}: {v}")
    L += ["", "## Quantization: balanced accuracy (%) and traffic (MiB)", "",
          "| Scheme | Setting | Bal. acc. | Traffic MiB |", "|---|---|---|---|"]
    for qz in ["fp32", "int8", "cosine", "dynamic"]:
        for key in ["none"] + [f"{m}_eps{e}" for m in ["gaussian", "laplace"] for e in ["1", "5", "10"]]:
            k = f"{key}_{qz}"
            if k in runs:
                L.append(f"| {qz} | {key} | {ms(k, 'final_bacc')} | {ms(k, 'total_MiB', 1.0)} |")
    L += ["", "## Per-hospital balanced accuracy (%), FP32", "",
          "| Hospital | No noise | Gaussian ε=5 | Gaussian ε=10 | Laplace ε=5 |", "|---|---|---|---|---|"]
    keys = ["none_fp32", "gaussian_eps5_fp32", "gaussian_eps10_fp32", "laplace_eps5_fp32"]
    for h in range(6):
        cells = []
        for k in keys:
            v = [100 * s["bacc_per_centre"][h] for s in runs.get(k, [])]
            cells.append(f"{np.mean(v):.1f}" if v else "–")
        L.append(f"| {h} | " + " | ".join(cells) + " |")
    L += ["", "## Privacy actually spent (check)", "", "| Run | ε spent | σ | q | mean batch |", "|---|---|---|---|---|"]
    for k in sorted(runs):
        if k.endswith("_fp32") and k != "none_fp32":
            s = runs[k][0]
            L.append(f"| {k} | {s['eps_spent']:.4g} | {s['sigma']:.4g} | {s.get('q', 1)} | {s.get('mean_batch', 0):.0f} |")
    path = os.path.join(args.out_dir, "summary_final_v3.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\nwritten", path)


if __name__ == "__main__":
    main()
