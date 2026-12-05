# Fed-ISIC2019 results: final_v2 (test set, mean ± std over seeds)

## Laplace vs Gaussian at the same privacy budget (FP32)

| ε | Laplace bal. acc. (%) | Gaussian bal. acc. (%) | Laplace acc. (%) | Gaussian acc. (%) |
|---|---|---|---|---|
| no noise | 52.64 ± 0.00 | (same) | 58.15 ± 0.00 | (same) |
| 1 | 15.32 ± 0.95 | 28.11 ± 0.54 | 24.94 ± 3.14 | 57.50 ± 0.76 |
| 2 | 17.57 ± 0.62 | 32.41 ± 1.14 | 30.90 ± 1.24 | 56.88 ± 0.60 |
| 5 | 21.40 ± 0.45 | 39.65 ± 0.77 | 44.52 ± 2.22 | 56.34 ± 0.53 |
| 10 | 23.76 ± 0.27 | 43.58 ± 0.73 | 54.12 ± 1.73 | 53.31 ± 0.46 |
| 10000 | 48.29 ± 0.16 | 51.52 ± 0.14 | 61.43 ± 0.60 | 59.31 ± 0.28 |

## Quantization: balanced accuracy (%) and traffic (MiB)

| Scheme | No noise | Gaussian ε=5 | Laplace ε=5 | Traffic no noise | Traffic Gaussian | Traffic Laplace |
|---|---|---|---|---|---|---|
| fp32 | 52.64 ± 0.00 | 39.65 ± 0.77 | 21.40 ± 0.45 | 46.93 ± 0.00 | 46.93 ± 0.00 | 14.08 ± 0.00 |
| int8 | 52.52 ± 0.15 | 39.71 ± 1.09 | 19.66 ± 0.45 | 11.76 ± 0.00 | 11.76 ± 0.00 | 3.53 ± 0.00 |
| cosine | 52.51 ± 0.17 | 39.36 ± 1.23 | 20.27 ± 0.69 | 29.53 ± 0.00 | 29.53 ± 0.00 | 8.98 ± 0.00 |
| dynamic | 52.62 ± 0.11 | 40.16 ± 1.06 | 19.29 ± 1.69 | 24.85 ± 0.00 | 24.85 ± 0.00 | 7.55 ± 0.00 |

## Per-hospital balanced accuracy (%), Gaussian ε=5 vs no noise

| Hospital | No noise | Gaussian ε=5 | Laplace ε=5 |
|---|---|---|---|
| 0 | 49.9 | 36.8 | 20.2 |
| 1 | 74.8 | 49.5 | 22.6 |
| 2 | 68.2 | 42.3 | 22.1 |
| 3 | 46.2 | 34.1 | 21.1 |
| 4 | 49.6 | 46.5 | 35.0 |
| 5 | 64.6 | 55.8 | 34.8 |
