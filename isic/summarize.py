"""Step 5: turn a folder of final runs into tables (mean +- std over seeds).

    python -m isic.summarize            -> results_isic/final    -> summary.md
    python -m isic.summarize final_v2   -> results_isic/final_v2 -> summary_final_v2.md
"""
import glob
import sys
import json
import re
from collections import defaultdict

import numpy as np

runs = defaultdict(list)
SUB = sys.argv[1] if len(sys.argv) > 1 else "final"
for f in glob.glob(f"results_isic/{SUB}/*.json"):
    r = json.load(open(f))
    key = re.sub(r"_s\d+$", "", r["config"]["name"])
    runs[key].append(r["summary"])


def stat(key, field, scale=100):
    v = [s[field] * scale for s in runs.get(key, [])]
    return f"{np.mean(v):.2f} ± {np.std(v):.2f}" if v else "–"


lines = [f"# Fed-ISIC2019 results: {SUB} (test set, mean ± std over seeds)", ""]
lines += ["## Laplace vs Gaussian at the same privacy budget (FP32)", "",
          "| ε | Laplace bal. acc. (%) | Gaussian bal. acc. (%) | Laplace acc. (%) | Gaussian acc. (%) |",
          "|---|---|---|---|---|"]
lines.append(f"| no noise | {stat('none_fp32', 'final_bacc')} | (same) | {stat('none_fp32', 'final_acc')} | (same) |")
for e in ["1", "2", "5", "10", "10000"]:
    lines.append(f"| {e} | {stat(f'laplace_eps{e}_fp32', 'final_bacc')} | {stat(f'gaussian_eps{e}_fp32', 'final_bacc')} | "
                 f"{stat(f'laplace_eps{e}_fp32', 'final_acc')} | {stat(f'gaussian_eps{e}_fp32', 'final_acc')} |")
lines += ["", "## Quantization: balanced accuracy (%) and traffic (MiB)", "",
          "| Scheme | No noise | Gaussian ε=5 | Laplace ε=5 | Traffic no noise | Traffic Gaussian | Traffic Laplace |",
          "|---|---|---|---|---|---|---|"]
for q in ["fp32", "int8", "cosine", "dynamic"]:
    keys = [f"none_{q}", f"gaussian_eps5_{q}", f"laplace_eps5_{q}"]
    lines.append(f"| {q} | " + " | ".join(stat(k, "final_bacc") for k in keys) + " | "
                 + " | ".join(stat(k, "total_MiB", 1) for k in keys) + " |")
lines += ["", "## Per-hospital balanced accuracy (%), Gaussian ε=5 vs no noise", "",
          "| Hospital | No noise | Gaussian ε=5 | Laplace ε=5 |", "|---|---|---|---|"]
for c in range(6):
    vals = []
    for k in ["none_fp32", "gaussian_eps5_fp32", "laplace_eps5_fp32"]:
        v = [s["bacc_per_centre"][c] * 100 for s in runs.get(k, [])]
        vals.append(f"{np.mean(v):.1f}" if v else "–")
    lines.append(f"| {c} | " + " | ".join(vals) + " |")

text = "\n".join(lines)
open("results_isic/summary.md" if SUB == "final" else f"results_isic/summary_{SUB}.md", "w").write(text + "\n")
print(text)
