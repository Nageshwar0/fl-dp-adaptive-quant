# Related work and safe novelty claims for the Fed-ISIC2019 extension

Differentially private federated learning has been run on Fed-ISIC2019 before, so the paper must not claim to be the first. Its defensible contribution is narrower and still new: a Laplace-versus-Gaussian comparison at matched total (ε, δ) under one accountant that is checked against an independent library, on naturally split hospital data, together with each hospital's gain from joining, communication-efficient quantization and a measured deployment.

## What earlier work already covers

### DP federated learning on Fed-ISIC2019

FLamby defined Fed-ISIC2019 and its benchmark, with an ImageNet-pretrained EfficientNet fine-tuned under a weighted focal loss and balanced accuracy as the metric [Ogier du Terrail et al. 2022](https://doi.org/10.52202/068431-0384). Its own differential-privacy example used Fed-Heart-Disease only, because Opacus did not support the normalization layers of the Fed-ISIC2019 baseline network. Our frozen-feature head sidesteps exactly that obstacle, which is worth one sentence in the method section.

The APPFL framework paper later added client-side DP noise and reported Fed-ISIC2019 accuracy at several ε values, with accuracy falling as ε shrinks [Li et al. 2024](https://doi.org/10.48550/arXiv.2409.11585) (not read in full). Its text names neither the noise mechanism nor the privacy accountant; its numbers sit in a figure that we could not read. The safe wording is therefore that DP on Fed-ISIC2019 has been demonstrated, but without a mechanism comparison or a stated total-privacy accounting.

### Accuracy ceilings on Fed-ISIC2019

Our no-noise federated result (53.8% balanced accuracy, seed 0 of v3) sits where frozen-feature models land and well below fine-tuned networks. A recent preprint trains the same kind of model, a linear head on frozen ImageNet EfficientNet-B0 features, and reports 54.8% balanced accuracy for size-weighted FedAvg without privacy [Malkani 2026](https://doi.org/10.48550/arXiv.2611.22904); this agrees closely with our v2 baseline (52.6%) and supports our pipeline. Networks fine-tuned end to end reach about 75% with FedAvg [Siomos et al. 2024](https://doi.org/10.48550/arXiv.2410.02006), so the frozen backbone is a real limitation that the paper has to state. The trade is deliberate: with private training, linear models on good pretrained features often beat private end-to-end training at moderate budgets, for example 92.7% on CIFAR-10 at ε = 2 from SimCLR features against much lower end-to-end results [Tramèr and Boneh 2020](https://doi.org/10.48550/arXiv.2011.11660).

## Laplace versus Gaussian noise

The literature supports our finding that L1-clipped Laplace noise collapses in high dimensions, and the one contrary result is not a matched comparison. Because an L1 norm can be up to √d times the L2 norm, standard Laplace DP-SGD degrades sharply as the model grows: at ε ≈ 0.88 a CNN on MNIST reaches 96.1% with Gaussian noise but 16.4% with L1 Laplace [Mohammady et al. 2026](https://doi.org/10.48550/arXiv.2602.23516). That paper argues that Laplace can win only under strict privacy in low dimensions or with its modified L2 variant; our 10,248-parameter head is firmly in the high-dimensional regime, and our 13 to 20 point Gaussian advantage matches its picture.

A thesis reporting the opposite, Laplace beating Gaussian in federated learning, compares the two at the same nominal per-round ε, without gradient clipping, with Gaussian carrying δ = 0.01 and with no accountant for the total over 200 rounds [Varsani 2025](https://doi.org/10.48550/arXiv.2510.09691). Its result reflects that calibration, not a comparison at matched total privacy, and the paper can say so in one sentence. Other work harmonizes the mechanisms through Rényi DP rather than comparing them [Feng et al. 2024](https://doi.org/10.1145/3714393.3726517) (not read in full).

## Methods the paper relies on

The privacy machinery is standard and should be cited as such. DP-SGD clips per-example gradients and adds Gaussian noise [Abadi et al. 2016](https://doi.org/10.1145/2976749.2978318) (not read in full); Rényi DP composes the steps and gives the Laplace bound we use [Mironov 2017](https://doi.org/10.1109/csf.2017.11) (not read in full); the sampled Gaussian mechanism covers our mini-batches [Mironov et al. 2019](https://doi.org/10.48550/arXiv.1908.10530) (not read in full); the RDP-to-(ε, δ) conversion follows [Balle et al. 2019](https://doi.org/10.48550/arXiv.1905.09982) (not read in full); and the textbook definitions come from [Dwork and Roth 2014](https://doi.org/10.1561/0400000042) (not read in full). The implementation uses Opacus for accounting [Yousefpour et al. 2021](https://doi.org/10.48550/arXiv.2109.12298) (not read in full) and Flower for the deployment test [Beutel et al. 2020](https://doi.org/10.48550/arXiv.2007.14390) (not read in full), with FedAvg aggregation [McMahan et al. 2016](https://doi.org/10.48550/arXiv.1602.05629) (not read in full).

Averaging each image's gradient over several augmented views before clipping keeps one clipped contribution per image, so it adds augmentation at no privacy cost; on CIFAR-10 at ε = 8 it raised accuracy from 71.2% to 78.4% [De et al. 2022](https://doi.org/10.48550/arXiv.2204.13650). The backbone is ConvNeXt [Liu et al. 2022](https://doi.org/10.1109/cvpr52688.2022.01167) (not read in full). The images come from HAM10000 [Tschandl et al. 2018](https://doi.org/10.1038/sdata.2018.161) (not read in full), BCN20000 [Hernández-Pérez et al. 2024](https://doi.org/10.1038/s41597-024-03387-w) (not read in full) and the ISIC challenge data [Codella et al. 2017](https://doi.org/10.48550/arXiv.1710.05006) (not read in full).

## Claims to make and claims to avoid

| Claim | Status | Basis |
|---|---|---|
| First DP federated learning on Fed-ISIC2019 | Avoid | APPFL reported DP results on it |
| First Laplace vs Gaussian comparison | Avoid | Several papers compare them |
| Laplace vs Gaussian at matched total (ε, δ), one accountant, checked against Google's dp-accounting, on naturally split hospital data | Safe | None of the papers found does this on cross-silo medical data |
| Per-hospital gain from collaboration under DP (alone vs pooled vs federated) | Safe, as an empirical result | FLamby compares local and pooled without DP |
| Dynamic quantization measured on the wire in a Flower deployment, with real bytes and seconds | Safe | Base paper reports simulated bit counts only |
| Frozen-feature results match a published frozen-feature FedAvg baseline | Safe | 52.6–53.8% vs 54.8% |
| Our accuracy is competitive with fine-tuned Fed-ISIC2019 models | Avoid | About 75% with full fine-tuning |

Coverage: the APPFL paper's Fed-ISIC2019 numbers are in a figure we could not read, FLamby's own Fed-ISIC2019 numbers appear only in its figures, and the methodological papers were cited without a full read in this session; no connector for paper search was enabled, so the sweep used web search, Crossref and arXiv.
