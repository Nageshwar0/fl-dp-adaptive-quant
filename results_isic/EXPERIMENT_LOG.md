# Extension experiment log: Fed-ISIC2019

Running record of decisions and important results for the extension of our
reproduction. Every number here comes from our own Kaggle runs on the real
Fed-ISIC2019 data. Newest entries at the bottom.

## 2026-12-04: Goal and approval

The professor asked for three extensions after the reproduction:
1. Test on a real dataset instead of MNIST/CIFAR-10.
2. Compare Laplace and Gaussian noise in a table.
3. Use meaningful privacy budgets (ε = 1–10) instead of ε = 10,000.

We proposed **Fed-ISIC2019** (FLamby benchmark): real dermoscopy images from 6
medical centres, 8 classes, split by the centre that collected them. The base
paper never used it (its medical datasets were Chest X-ray, PAP-Smear and
BreakHis, split into 10 clients). The professor approved it on 2026-12-04, on
the condition that the method is properly implemented and evaluated on it.

Dataset: https://huggingface.co/datasets/flwrlabs/fed-isic2019
(23,247 images; 18,597 train / 4,650 test; CC BY-NC 4.0)

## 2026-12-04: Design decisions

| Decision | Choice | Reason |
|---|---|---|
| Model | ImageNet-pretrained EfficientNet-B0 as a frozen feature extractor (1280-d), federated softmax classifier on top | Standard model for this dataset; training only the last layer needs far less noise for the same ε |
| Clients | All 6 centres in every round | Only 6 clients exist |
| Privacy unit | Record level (one patient image) per hospital | Matches the hospital setting |
| ε meaning | Total over the whole training, δ = 1e-5 | Honest guarantee for the full run |
| DP mechanism | Per-example clipping (L1 for Laplace, L2 for Gaussian), noise added to the clipped gradient sum in every local step | Proper sensitivity bound; replaces the base paper's λ-based sensitivity, which we showed is unstable |
| Accounting | Rényi DP composition over all steps, converted to (ε, δ); no subsampling amplification for either mechanism | Same accounting for both mechanisms, so the comparison is fair |
| Class imbalance | Class-weighted loss, weights from each hospital's own label counts, capped at 10 | Class 1 dominates; without it the model mostly predicts class 1 |
| Metrics | Balanced accuracy (main), accuracy, per-centre balanced accuracy | Balanced accuracy is the standard metric for ISIC 2019 |
| Tuning | 10% validation split from each hospital; test set used only for the final runs | Avoids tuning on the test set |
| Quantization | FP32, INT8, Cosine (32 to 8 bits), Dynamic (importance-scaled), applied after the noise | Quantization after noise is post-processing, so it cannot weaken the DP guarantee |
| Seeds | 5 per final setting | Reliable means and standard deviations |
| ε values | 1, 2, 5, 10, plus 10,000 (base paper value) and no noise | Covers the meaningful range and links back to the reproduction |

## 2026-12-04: Feature extraction (Step 1)

`isic/extract_features.py` on a Kaggle T4 GPU, about 1 minute. Per-centre
counts match the official split exactly:

| Centre | Train | Test |
|---|---|---|
| 0 (BCN) | 9,930 | 2,483 |
| 1 (HAM_vidir_molemax) | 3,163 | 791 |
| 2 (HAM_vidir_modern) | 2,691 | 672 |
| 3 (HAM_rosendahl) | 1,807 | 452 |
| 4 (MSK) | 655 | 164 |
| 5 (HAM_vienna_dias) | 351 | 88 |

Strong non-IID: centre 1 has 2,977 of its 3,163 training images in class 1;
centres 4 and 5 contain only 3 to 5 of the 8 classes.

## 2026-12-04: Tuning round 1 (Step 3, validation only)

21 runs, `results_isic/tuning.json`. Score = validation balanced accuracy,
mean over the last 20% of rounds.

| Mechanism | Best setting | Val. balanced acc. |
|---|---|---|
| No noise | lr 10, 100 rounds × 5 local steps | 50.4% |
| Gaussian ε = 5 | lr 10, 100 × 5, L2 clip 2.0 | 36.3% |
| Laplace ε = 5 | lr 10, 30 × 1, L1 clip 25 | 21.9% |

(Chance level with 8 classes: 12.5%.)

Observations:
- At the same ε = 5, Gaussian keeps far more accuracy than Laplace (36% vs 22%).
  The L1 bound needed by Laplace forces much more noise per coordinate in a
  10,248-parameter model.
- Under noise, plain accuracy stays near 60% while balanced accuracy drops:
  the noisy model falls back to the majority class. Balanced accuracy is the
  right metric.
- Three best values sat at the edge of the grid (lr 10, Gaussian clip 2.0,
  Laplace 30 rounds), so a second tuning round was added (`isic/tune_extra.py`).
