"""Step 1: turn every Fed-ISIC2019 image into a 1280-number feature vector.

We use an ImageNet-pretrained EfficientNet-B0 as a fixed feature extractor.
Only the small classifier on top of these features is trained later with
federated learning, so this script runs once and never again.

Run on a Kaggle notebook with GPU and Internet switched ON:
    pip install -q datasets
    python isic/extract_features.py --out /kaggle/working/isic_features.npz

Output (one .npz file, about 60 MB):
    Xtr, ytr, ctr  train features, labels (0-7), center id (0-5)
    Xte, yte, cte  test features, labels, center id
"""
import argparse
import time

import numpy as np
import torch
from datasets import load_dataset
from torchvision import models, transforms

# Same preprocessing as ImageNet training of EfficientNet-B0.
# FLamby images are already resized so the shorter side is 224 px.
TF = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_backbone(device):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    net = models.efficientnet_b0(weights=weights)
    net.classifier = torch.nn.Identity()  # keep the 1280-d pooled features
    return net.eval().to(device)


@torch.no_grad()
def extract(split, net, device, batch_size):
    feats, labels, centers = [], [], []
    batch, t0 = [], time.time()

    def flush():
        x = torch.stack([TF(img.convert("RGB")) for img, _, _ in batch]).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            f = net(x)
        feats.append(f.float().cpu().numpy())
        labels.extend(lbl for _, lbl, _ in batch)
        centers.extend(c for _, _, c in batch)
        batch.clear()

    for i, row in enumerate(split):
        batch.append((row["image"], row["label"], row["center"]))
        if len(batch) == batch_size:
            flush()
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(split)} images, {time.time() - t0:.0f}s", flush=True)
    if batch:
        flush()
    return (np.concatenate(feats).astype(np.float32),
            np.asarray(labels, dtype=np.int64),
            np.asarray(centers, dtype=np.int64))


def summary(name, y, c):
    print(f"{name}: {len(y)} images")
    for k in range(int(c.max()) + 1):
        m = c == k
        counts = np.bincount(y[m], minlength=8)
        print(f"  center {k}: {m.sum():5d} images, per class {counts.tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="isic_features.npz")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    ds = load_dataset("flwrlabs/fed-isic2019")
    print(ds)
    net = build_backbone(device)

    out = {}
    for split, tag in [("train", "tr"), ("test", "te")]:
        print(f"extracting {split} ...", flush=True)
        X, y, c = extract(ds[split], net, device, args.batch_size)
        summary(split, y, c)
        out[f"X{tag}"], out[f"y{tag}"], out[f"c{tag}"] = X, y, c

    np.savez_compressed(args.out, **out)
    print("saved", args.out, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
