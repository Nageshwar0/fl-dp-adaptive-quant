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

## 2026-12-04: Tuning round 2 (validation only)

`isic/tune_extra.py` checked the grid edges from round 1 (lr 5; Gaussian clip
3 and 4; Laplace 10 and 20 rounds). Settings chosen for the first final run
(`results_isic/final_settings.json`):

| Mechanism | lr | Rounds × local steps | Clip |
|---|---|---|---|
| No noise | 10 | 100 × 5 | none |
| Gaussian | 5 | 100 × 5 | L2 4.0 |
| Laplace | 10 | 30 × 1 | L1 25 |

## 2026-12-04: Final run v1 (test set, 5 seeds, settings tuned at ε = 5)

100 runs, `results_isic/final/`, tables in `results_isic/summary.md`.
Balanced accuracy (%), mean ± std over 5 seeds:

| ε | Laplace | Gaussian |
|---|---|---|
| no noise | 52.64 | 52.64 |
| 1 | 15.32 ± 0.95 | 25.33 ± 0.85 |
| 2 | 17.57 ± 0.62 | 32.00 ± 1.27 |
| 5 | 21.40 ± 0.45 | 39.65 ± 0.77 |
| 10 | 23.76 ± 0.27 | 42.24 ± 0.53 |
| 10,000 | 24.55 ± 0.00 | 44.04 ± 0.05 |

Quantization (balanced accuracy %, traffic MiB over the run):

| Scheme | No noise | Gaussian ε=5 | Laplace ε=5 | Traffic (no noise / Gaussian) |
|---|---|---|---|---|
| FP32 | 52.64 | 39.65 | 21.40 | 46.93 |
| INT8 | 52.52 | 39.71 | 19.66 | 11.76 (−75%) |
| Cosine | 52.51 | 39.36 | 20.27 | 29.53 (−37%) |
| Dynamic | 52.62 | 40.16 | 19.29 | 24.85 (−47%) |

Per-hospital balanced accuracy (%), no noise / Gaussian ε=5 / Laplace ε=5:
0: 49.9 / 36.8 / 20.2; 1: 74.8 / 49.5 / 22.6; 2: 68.2 / 42.3 / 22.1;
3: 46.2 / 34.1 / 21.1; 4: 49.6 / 46.5 / 35.0; 5: 64.6 / 55.8 / 34.8.

Findings:
- Gaussian beats Laplace at every ε, by 10 to 18 points; at ε = 1 Laplace is
  close to chance (15% vs 12.5%).
- Meaningful privacy costs accuracy: Gaussian at ε = 10 is about 10 points
  below no noise.
- Dynamic quantization keeps accuracy (52.62 vs 52.64 without noise; 40.16 vs
  39.65 with Gaussian ε = 5) while sending 47% less data: the base paper's
  main claim holds on real hospital data.
- Noise hurts the large hospitals most (hospital 1: 74.8 to 49.5); the two
  smallest hospitals lose much less.
- The no-noise reference has zero spread across seeds because training
  without noise and in FP32 is deterministic (zero start, full batches).

Limitation found: settings were tuned only at ε = 5. At ε = 10,000 (almost
no noise) Gaussian reaches only 44.0% and Laplace 24.6%, below the no-noise
52.6%, because the ε = 5 settings (few steps, tight clipping) hold the model
back when noise is tiny. The best Gaussian clip (4.0) was again the largest
tried.

Decision: tune every (mechanism, ε) pair separately, with larger clips
(Gaussian up to 8, Laplace up to 100), then rerun the final experiments
(`isic/tune_per_eps.py`, `isic/run_final_v2.py`). The v1 results above are
kept unchanged in `results_isic/final/` for the record.

## 2026-12-05: Per-ε tuning (v2, validation only)

`isic/tune_per_eps.py`, 150 runs, `results_isic/tuning_per_eps.json`.
Best setting per (mechanism, ε), chosen by validation balanced accuracy
(mean over the last 20% of rounds), saved in `final_v2_settings.json`:

| Mechanism | ε | lr | Rounds × local steps | Clip | Val. bal. acc. |
|---|---|---|---|---|---|
| Gaussian | 1 | 5 | 50 × 2 | L2 2 | 27.4% |
| Gaussian | 2 | 5 | 100 × 5 | L2 2 | 31.5% |
| Gaussian | 5 | 5 | 100 × 5 | L2 4 | 37.0% |
| Gaussian | 10 | 5 | 100 × 5 | L2 8 | 41.1% |
| Gaussian | 10,000 | 10 | 100 × 5 | L2 8 | 49.3% |
| Laplace | 1, 2, 5, 10 | 10 | 30 × 1 | L1 25 | 17.6 / 19.1 / 21.9 / 23.9% |
| Laplace | 10,000 | 10 | 100 × 5 | L1 100 | 43.9% |

Observations:
- The best clip grows with ε for Gaussian (2 → 4 → 8): less noise lets the
  model keep larger gradients.
- Laplace keeps the same setting for ε = 1 to 10 (tight clip, few steps):
  its noise grows with the number of steps, so it prefers short training.
- Gaussian ε = 10 picked clip 8, the largest tried, but only 0.35 points
  above clip 4, so the curve is flattening. At ε = 10,000 both picked the
  largest clip, as expected with almost no noise.

## 2026-12-05: Final run v2 (test set, 5 seeds, per-ε settings)

100 runs, `results_isic/final_v2/`, tables in `results_isic/summary_final_v2.md`.
75 of the 100 runs use the same setting as v1 and gave exactly the same
numbers (the code is deterministic for a fixed seed). 25 runs changed:
Gaussian ε = 1, 2, 10, 10,000 and Laplace ε = 10,000.

Balanced accuracy (%), mean ± std over 5 seeds (plain accuracy in brackets):

| ε | Laplace | Gaussian | Gap | Change vs v1 (Gaussian) |
|---|---|---|---|---|
| no noise | 52.64 (58.15) | 52.64 (58.15) | – | – |
| 1 | 15.32 ± 0.95 (24.9) | 28.11 ± 0.54 (57.5) | 12.8 | +2.8 |
| 2 | 17.57 ± 0.62 (30.9) | 32.41 ± 1.14 (56.9) | 14.8 | +0.4 |
| 5 | 21.40 ± 0.45 (44.5) | 39.65 ± 0.77 (56.3) | 18.3 | 0 |
| 10 | 23.76 ± 0.27 (54.1) | 43.58 ± 0.73 (53.3) | 19.8 | +1.3 |
| 10,000 | 48.29 ± 0.16 (61.4) | 51.52 ± 0.14 (59.3) | 3.2 | +7.5 |

Quantization and per-hospital results are unchanged from v1 (same ε = 5
settings): Dynamic keeps 52.62 / 40.16 / 19.29% balanced accuracy for no
noise / Gaussian ε = 5 / Laplace ε = 5 while sending 24.85 MiB instead of
46.93 MiB (−47%).

Findings:
- Gaussian beats Laplace at every meaningful ε, by 13 to 20 points.
- With per-ε tuning, ε = 10,000 is now close to no noise (Gaussian 51.5%,
  Laplace 48.3% vs 52.6%), so the v1 gap at ε = 10,000 was a tuning effect,
  not a bug.
- Laplace at ε = 10 reaches 54% plain accuracy but only 24% balanced
  accuracy: it mostly predicts the majority class. Plain accuracy alone
  would hide this.
- Meaningful privacy still costs accuracy: Gaussian ε = 10 is 9 points below
  no noise; ε = 1 is 24.5 points below.

## 2026-12-05: Decision: v2 results are final

The team chose to freeze the v2 results as the final extension results (no
further tuning). Gaussian ε = 10 stays at clip 8; the next clip down scored
only 0.35 points lower on validation, so more tuning would likely add well
under 1 point. Next: update the paper and the poster with the v2 results.

## 2026-12-05: Plan for v3 (goal: higher accuracy at the same ε = 1–10)

Agreed with the team (compute budget about 20–25 hours). v2 stays as the
fallback and is not changed.
1. Stronger frozen backbones: ConvNeXt-Base (ImageNet-22k), EfficientNet-V2-M
   (ImageNet-21k), DINOv2 ViT-B/14; EfficientNet-B0 (v2) as reference. Only
   general-purpose weights, never a skin-image model (HAM10000/ISIC images are
   inside Fed-ISIC2019). Picked on validation (`isic/screen_backbones.py`).
2. Augmented views (8 per image), gradients averaged over views before clipping.
3. Mini-batch (Poisson-sampled) training for Gaussian with the Opacus RDP
   accountant; Laplace keeps full-batch training.
4. Check all ε values against Google's `dp-accounting` library.
5. Per-ε tuning, final runs (5 seeds), quantization at ε = 1, 5, 10.
6. Flower demo with 6 hospital clients (MB and seconds per round).
Left out: LoRA / full-network private fine-tuning (too costly for the budget).

## 2026-12-05: v3 step 1, backbone screening (validation only)

Kaggle T4, about 70 minutes. Features in the Kaggle output `v3_step1/features/`
(not in the repo, too large); scores in `v3_step1/screening.json`. Same v2
training code; best of 2 runs (no noise) and 6 runs (Gaussian ε = 5) each.
The EfficientNet-B0 scores are exactly the v2 validation scores, so the
pipeline is unchanged.

| Backbone | Features | No noise | Gaussian ε = 5 | Laplace ε = 5 |
|---|---|---|---|---|
| EfficientNet-B0 (v2) | 1280 | 50.44 | 37.01 | 21.89 |
| ConvNeXt-Base (IN-22k) | 1024 | **52.41** | **40.23** | 20.64 |
| EfficientNet-V2-M (IN-21k) | 1280 | 51.68 | 37.72 | 19.55 |
| DINOv2 ViT-B/14 | 768 | 48.73 | 37.95 | 19.09 |

Validation balanced accuracy (%), mean over the last 20% of rounds.
ConvNeXt-Base is best (+2.0 points without noise, +3.2 with Gaussian ε = 5)
and is chosen for the rest of v3. The gain from a stronger frozen backbone is
small: the linear head on frozen ImageNet features is the main limit.
Laplace is weak with every backbone (19–22%).

## 2026-12-05: v3 step 2 (code): 8 augmented views with ConvNeXt-Base

`isic/extract_views_v3.py`: features of the 8 flips/90° rotations of every
image (dermoscopy has no fixed orientation). Training will average each
image's gradient over its 8 views before clipping, so the image still counts
once for privacy. View 0 is checked against the step-1 features.

2026-12-05, step 2 first attempt: stopped. It ran on the GPU (`device: cuda`)
but at about 0.5 images/s (over 10 h estimated). Fix: all 8 views in one
forward pass as contiguous channels-last tensors, cuDNN benchmark on, and a
short speed test before the full run.

## 2026-12-06: v3 step 2 done (augmented views)

Kaggle GPU (second attempt, after the speed fix): 33.7 images/s, about 13 min.
`convnext_base_views.npz`: train (18,597 × 8 × 1024), test (4,650 × 8 × 1024),
float16, 335 MB, kept on Kaggle. Check: view 0 equals the step-1 ConvNeXt
features (cosine min 1.0000 for train and test).

## 2026-12-06: v3 step 3 (code): training with views + mini-batch Gaussian

- `isic/federated_v3.py`: each image's gradient is averaged over its 8 views and
  then clipped (L2 norm computed exactly from the views' Gram matrices; checked
  against explicit per-image gradients on real features, error about 1e-7).
  Gaussian uses Poisson-sampled mini-batches with rate q; Laplace and no noise
  stay full batch. Model, class weights, FedAvg and quantization are unchanged.
- `isic/privacy_v3.py`: Opacus RDP accountant for the sampled Gaussian; v2
  accountant for full-batch steps.
- `isic/check_accounting.py`: compares our ε with Google's dp-accounting (RDP
  and PLD); stops the run if ours is more than 3% optimistic.
- `isic/tune_v3.py`: 149 validation runs (Gaussian: lr 5/10, clip 2/4/8,
  q·E 0.05·10, 0.1·5, 0.25·5, plus full batch at ε = 5; Laplace: lr 5/10,
  clip 25/50, schedules 30×1 and 50×2, wider at ε = 10,000; no noise lr 5/10/20).
- `isic/run_final_v3.py`, `isic/summarize_v3.py`: 160 final runs (5 seeds),
  quantization at ε = 1, 5, 10; can be split by seed over several accounts.

## 2026-12-06: v3 step 3 running; accounting check PASSED

`check_accounting.py` on Kaggle: our ε matches Google's dp-accounting RDP
accountant in all 24 settings (largest gap 0.34%); dp-accounting's tighter PLD
accountant gives 5–9% lower ε, so our ε values are slightly conservative.

Tuning is slower than planned: full-batch Laplace with 8 views takes about
8.75 s per step, so each ε = 10,000 Laplace run with 100 × 5 steps takes about
73 min. At 7.3 h the run was at job 124/149 and will not finish the last jobs
within Kaggle's 12-hour limit. Fix: `tune_v3.py --jobs FIRST LAST` runs a range
of jobs on another account (jobs 132–149 in parallel); `run_final_v3.py
--tuning` accepts several tuning files and merges them.

## 2026-12-06: v3 baselines (code): local-only and pooled

Agreed with the team: add the two standard federated-learning comparisons, so
the paper can say whether joining the federation helps each hospital.
`isic/baselines_v3.py`: local (each hospital alone, scored on its own test
images) and pooled (all images in one place), no noise and Gaussian at
ε = 1, 5, 10, same features and code as v3; 38 validation tuning runs per model
(lr, clip, q), then 5 seeds on the test set. Runs on a teammate's Kaggle
account while the main v3 tuning finishes; `--part local` / `--part pooled`
can be split over two accounts.

## 2026-12-06: Decision: cut step 4 to stay near the compute budget

Compute used so far is about 18–20 h (about 2.2 h lost to the slow first
step-2 attempt; tuning took about 12 h instead of 3–5 h because full-batch
Laplace with 8 views is slow). The team agreed to cut step 4:
kept, 5 seeds: no noise; Gaussian at ε = 1, 2, 5, 10, 10,000; Laplace at
ε = 1, 2, 5, 10; quantization (INT8, Cosine, Dynamic) for no noise and Gaussian
at ε = 1, 5, 10. Left out of v3: Laplace at ε = 10,000 and Laplace with
quantization (reported from v2). 110 final runs, split by seed over 3 accounts.

## 2026-12-06: v3 baselines done (local-only and pooled), test set, 5 seeds

Two teammates' Kaggle accounts (CPU). `v3_baselines_local/` (120 runs),
`v3_baselines_pooled/` (20 runs). ε spent matches the targets (1, 5, 10).
Balanced accuracy (%) on each hospital's own test images, mean of 5 seeds:

| Hospital | Local none | Local ε=1 | Local ε=5 | Local ε=10 | Pooled none | Pooled ε=1 | Pooled ε=5 | Pooled ε=10 |
|---|---|---|---|---|---|---|---|---|
| 0 | 56.4 | 32.6 | 44.3 | 48.2 | 53.1 | 32.9 | 45.8 | 48.8 |
| 1 | 77.2 | 35.3 | 58.1 | 59.7 | 68.6 | 45.4 | 69.2 | 68.6 |
| 2 | 73.8 | 28.0 | 44.0 | 51.9 | 69.0 | 43.1 | 61.9 | 62.7 |
| 3 | 57.2 | 28.7 | 41.3 | 46.2 | 39.6 | 33.1 | 39.9 | 37.7 |
| 4 | 63.0 | 40.9 | 51.1 | 55.7 | 55.6 | 49.3 | 53.3 | 50.7 |
| 5 | 44.1 | 20.3 | 25.6 | 27.3 | 76.4 | 48.7 | 67.5 | 66.6 |
| Mean | 62.0 | 31.0 | 44.1 | 48.2 | 60.4 | 42.1 | 56.3 | 55.9 |

Pooled model on all test images: no noise 56.52, ε = 1 36.90 ± 1.39,
ε = 5 51.61 ± 0.83, ε = 10 53.08 ± 0.89.

Findings (federated v3 comparison still to come):
- Without privacy, a hospital training alone is about as good as pooling on
  average (62.0 vs 60.4), and better for hospitals 3 and 4: their own model
  fits their own image style.
- With privacy, pooling wins clearly (ε = 5: 56.3 vs 44.1 on average). The
  same ε costs a small dataset far more accuracy, so sharing helps most when
  privacy is on.
- The smallest hospital (5, 351 images) gains the most from pooling:
  ε = 5, 25.6 alone vs 67.5 pooled.
- The pooled model with Gaussian ε = 5 reaches 51.6% on all test images,
  versus 39.7% for the v2 federated model at the same ε: the v3 pipeline
  (ConvNeXt, 8 views, mini-batch Gaussian) is a large improvement.

## 2026-12-06: v3 step 3 done: tuning (validation), federated

Stopped by Kaggle's 12-hour limit after 142 of 149 runs; the output was kept
(`results_isic/v3/tuning_v3.json`). The 7 missing runs are Laplace at
ε = 10,000 with lr 10, which step 4 no longer uses.

Best setting per (mechanism, ε), validation balanced accuracy (%), mean over
the last 20% of rounds, compared with the v2 tuning (EfficientNet-B0):

| Setting | lr | clip | q | Rounds × steps | v3 val. | v2 val. |
|---|---|---|---|---|---|---|
| No noise | 10 | – | 1 | 100 × 5 | 52.3 | 50.4 |
| Gaussian ε = 1 | 5 | L2 2 | 0.10 | 100 × 5 | 32.1 | 27.4 |
| Gaussian ε = 2 | 5 | L2 2 | 0.25 | 100 × 5 | 37.0 | 31.5 |
| Gaussian ε = 5 | 5 | L2 4 | 0.25 | 100 × 5 | 41.6 | 37.0 |
| Gaussian ε = 10 | 10 | L2 4 | 0.25 | 100 × 5 | 43.2 | 41.1 |
| Gaussian ε = 10,000 | 10 | L2 8 | 0.10 | 100 × 5 | 51.4 | 49.3 |
| Laplace ε = 1 | 5 | L1 25 | 1 | 30 × 1 | 16.3 | 17.6 |
| Laplace ε = 2 | 5 | L1 25 | 1 | 30 × 1 | 18.0 | 19.1 |
| Laplace ε = 5 | 10 | L1 25 | 1 | 30 × 1 | 20.7 | 21.9 |
| Laplace ε = 10 | 10 | L1 50 | 1 | 30 × 1 | 22.5 | 23.9 |

Findings:
- Federated Gaussian gains 2–5.5 points on validation over v2 at every ε.
- Mini-batches help a little: at ε = 5 the best full-batch (q = 1) score is
  40.2 against 41.6 with q = 0.25.
- Laplace does not gain (about 1 point lower than v2): its full-batch L1
  noise dominates whatever the features.
- The federated gain is much smaller than the pooled gain (pooled test 51.6%
  at ε = 5): in federated DP every hospital adds its own noise to its own
  update, so the total noise is higher than one noisy pooled model.

## 2026-12-06: v3 step 4 started; Flower deployment test (code)

Step 4 runs on 3 accounts in parallel (seeds 0–1, 2–3, 4), using the tuned
settings above. First result (seed 0): federated, no noise, 53.80% test
balanced accuracy (v2: 52.64%).

`isic/flower_demo.py`: the same v3 training, but the server and each of the
6 hospitals run as separate processes talking over gRPC with Flower (pinned
flwr 1.11.1). Clipping and noise run inside each hospital process; the server
only receives private, quantized updates. Measures real serialized bytes per
round, seconds per round and final test accuracy, for Gaussian ε = 5 with
FP32 and with Dynamic quantization.

2026-12-06, Flower test, first attempt failed at start-up: Flower 1.11 pins
protobuf 4.25, and importing Kaggle's preinstalled TensorFlow (Flower's
optional TensorBoard logging) then fails. Fix in `isic/flower_demo.py`: mark
TensorFlow as missing before importing Flower, so Flower skips that feature.

## 2026-12-06: Flower deployment test done (Gaussian ε = 5, seed 0)

Friend C's Kaggle (CPU), Flower 1.11.1, 1 server + 6 hospital processes over
gRPC, 100 rounds. `results_isic/v3/v3_flower/`.

| | FP32 | Dynamic |
|---|---|---|
| Test balanced accuracy | 43.52% | 43.14% |
| Upload per hospital per round (real bytes) | 32.2 KB | 19.6 KB on average (27 KB → 8.4 KB) |
| Total upload, all hospitals, 100 rounds | 18.8 MiB | 11.5 MiB (−39%) |
| Total download | 18.8 MiB | 14.8 MiB |
| Seconds per round (wall clock) | 0.84 | 0.86 |
| Hospital compute per round | 0.22 s | 0.22 s |
| Whole training | 84 s | 86 s |

Findings:
- The full private method runs as a real client–server system with a
  standard framework; one round takes under a second and each hospital
  sends about 32 KB (FP32) or 8–27 KB (Dynamic) per round.
- Dynamic quantization cuts the real upload by 39% at a cost of 0.4 points.
  The saving on the wire is smaller than the 47% bit count because 9- to
  16-bit values are sent as 16-bit integers.
- Per-hospital balanced accuracy (FP32): 42.2, 58.7, 57.4, 33.5, 44.1, 80.2.

## 2026-12-06: Literature check (novelty)

Memo with checked DOIs: `paper_notes/related_work_novelty.md`.
- DP federated learning on Fed-ISIC2019 already exists (APPFL, Li et al.
  2024), so the paper does not claim to be first.
- Safe novelty: Laplace vs Gaussian at matched total (ε, δ) with one
  accountant checked against dp-accounting, on naturally split hospital data;
  per-hospital gain from collaboration under DP; measured Flower deployment.
- Our frozen-feature baseline (52.6–53.8%) matches a published frozen
  EfficientNet-B0 FedAvg result (54.8%, Malkani 2026); fine-tuned networks
  reach about 75% (Siomos et al. 2024): a limitation to state.
- Laplace's collapse in high dimension agrees with Mohammady et al. 2026.

## 2026-12-06: v3 step 4 done: final test results (5 seeds), experiments complete

3 accounts (seeds 0–1, 2–3, 4), 110 runs, all present, ε spent equals the
targets in every run. Raw runs: `v3_step4_s01/`, `v3_step4_s23/`,
`v3_step4_s4/`; tables: `results_isic/v3/v3_final/`.

### Laplace vs Gaussian, federated, test balanced accuracy (%), mean ± std

| ε | Laplace v3 | Gaussian v3 | Gaussian v2 | Change (Gaussian) | Gap G − L (v3) |
|---|---|---|---|---|---|
| no noise | 53.80 | 53.80 | 52.64 | +1.2 | – |
| 1 | 16.25 ± 0.91 | 29.58 ± 1.26 | 25.33 | +4.3 | 13.3 |
| 2 | 17.50 ± 1.15 | 35.08 ± 1.56 | 32.00 | +3.1 | 17.6 |
| 5 | 19.84 ± 1.10 | 43.53 ± 1.53 | 39.65 | +3.9 | 23.7 |
| 10 | 20.76 ± 1.46 | 46.72 ± 0.96 | 43.58 | +3.1 | 26.0 |
| 10,000 | (v2: 48.29) | 52.64 ± 0.42 | 51.52 | +1.1 | – |

Laplace v3 is not better than v2 (v2: 15.32 / 17.57 / 21.40 / 23.76).

### Quantization (Gaussian), balanced accuracy (%) and total traffic

| Scheme | No noise | ε = 1 | ε = 5 | ε = 10 | Traffic MiB |
|---|---|---|---|---|---|
| FP32 | 53.80 | 29.58 | 43.53 | 46.72 | 37.55 |
| INT8 | 53.87 | 29.72 | 44.03 | 47.51 | 9.42 (−75%) |
| Cosine | 53.93 | 30.69 | 44.62 | 48.19 | 23.64 (−37%) |
| Dynamic | 53.83 | 28.97 | 41.82 | 46.47 | 19.89 (−47%) |

### Each hospital: alone vs federated vs pooled (own test images, %)

Mean over the 6 hospitals: no noise 62.0 / 59.7 / 60.4; ε = 1 31.0 / 33.5 /
42.1; ε = 5 44.1 / 51.9 / 56.3; ε = 10 48.2 / 55.8 / 55.9.
At ε = 5, federated vs alone: hospital 0 −4.0, 1 +6.6, 2 +15.3, 3 −6.9,
4 −4.1, 5 +40.1 (25.6 → 65.8).

### Findings
- v3 raises federated Gaussian accuracy by 3–4 points at every ε; Gaussian
  beats Laplace by 13–26 points, and the gap grows with ε.
- With privacy, federated learning beats training alone on average
  (+7.8 points at ε = 5, +7.6 at ε = 10) and nearly matches pooling at ε = 10
  (55.8 vs 55.9) without moving any image. At ε = 1 pooling is clearly better.
- The benefit is uneven: the smallest hospital gains most (+40 points), the
  three HAM hospitals (1, 2, 5) gain, while hospitals 0 (BCN), 3 and 4 (MSK)
  do better alone. They lose with pooling too, so this is data heterogeneity,
  not a federated effect.
- INT8 keeps accuracy (even +0.5–0.8 points) with 75% less traffic; Cosine is
  best on accuracy (−37% traffic); Dynamic costs 1.7 points at ε = 5 (−47%).
