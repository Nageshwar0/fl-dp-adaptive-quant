"""v3 Step 1: features from stronger frozen backbones.

Same idea as extract_features.py (one pass over the images, then only a small
classifier is trained), but with newer pretrained models. Only general-purpose
public weights are used, never a skin-image model (those were trained on
HAM10000/ISIC images, which are inside Fed-ISIC2019 and would leak test data).

Backbones (timm names):
  convnext_base   convnext_base.fb_in22k_ft_in1k     ImageNet-22k, 1024-d
  effnetv2_m      tf_efficientnetv2_m.in21k_ft_in1k  ImageNet-21k, 1280-d
  dinov2_b        vit_base_patch14_dinov2.lvd142m    DINOv2 self-supervised, 768-d
The v2 EfficientNet-B0 features (isic_features.npz) are reused as the reference.

Run on Kaggle with GPU and Internet ON:
    python -m isic.extract_features_v3 --out-dir /kaggle/working/v3_step1/features

Output: one .npz per backbone with the same keys as v2
(Xtr, ytr, ctr, Xte, yte, cte), images in the same order as v2.
"""
import argparse
import os
import time

import numpy as np
import timm
import torch
from datasets import load_dataset
from timm.data import create_transform, resolve_model_data_config

BACKBONES = {
    "convnext_base": dict(timm="convnext_base.fb_in22k_ft_in1k", kw={}),
    "effnetv2_m": dict(timm="tf_efficientnetv2_m.in21k_ft_in1k", kw={}),
    # DINOv2 is pretrained at 518 px; 224 px (16x16 patches) is its standard
    # linear-probe resolution and matches the 224 px FLamby images.
    "dinov2_b": dict(timm="vit_base_patch14_dinov2.lvd142m", kw={"img_size": 224}),
}


class Images(torch.utils.data.Dataset):
    def __init__(self, split, tf):
        self.split, self.tf = split, tf

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        row = self.split[i]
        return self.tf(row["image"].convert("RGB")), row["label"], row["center"]


def build(name, device):
    spec = BACKBONES[name]
    net = timm.create_model(spec["timm"], pretrained=True, num_classes=0, **spec["kw"])
    cfg = resolve_model_data_config(net)
    if name == "dinov2_b":
        cfg["input_size"] = (3, 224, 224)
    tf = create_transform(**cfg, is_training=False)
    print(f"{name}: {spec['timm']}, input {cfg['input_size']}, "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, transform {tf}", flush=True)
    return net.eval().to(device), tf


@torch.no_grad()
def extract(split, net, tf, device, batch_size, workers):
    dl = torch.utils.data.DataLoader(Images(split, tf), batch_size=batch_size,
                                     num_workers=workers, shuffle=False)
    feats, labels, centers, t0 = [], [], [], time.time()
    for b, (x, y, c) in enumerate(dl):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            f = net(x.to(device, non_blocking=True))
        feats.append(f.float().cpu().numpy())
        labels.append(y.numpy())
        centers.append(c.numpy())
        if (b + 1) % 20 == 0:
            print(f"  {(b + 1) * batch_size}/{len(split)} images, {time.time() - t0:.0f}s", flush=True)
    return (np.concatenate(feats).astype(np.float32),
            np.concatenate(labels).astype(np.int64),
            np.concatenate(centers).astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    ap.add_argument("--reference", default=None,
                    help="v2 isic_features.npz: checks that labels and centres come out in the same order")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    ds = load_dataset("flwrlabs/fed-isic2019")
    ref = np.load(args.reference) if args.reference else None

    for name in args.backbones:
        path = os.path.join(args.out_dir, f"{name}.npz")
        if os.path.exists(path):  # resume after an interruption
            print("skip, already done:", path)
            continue
        net, tf = build(name, device)
        out, t0 = {}, time.time()
        for split, tag in [("train", "tr"), ("test", "te")]:
            print(f"{name}: extracting {split} ...", flush=True)
            X, y, c = extract(ds[split], net, tf, device, args.batch_size, args.workers)
            out[f"X{tag}"], out[f"y{tag}"], out[f"c{tag}"] = X, y, c
            if ref is not None:
                assert np.array_equal(y, ref[f"y{tag}"]) and np.array_equal(c, ref[f"c{tag}"]), \
                    f"{name} {split}: image order differs from v2"
        np.savez_compressed(path, **out)
        print(f"saved {path} {({k: v.shape for k, v in out.items()})} in {time.time() - t0:.0f}s", flush=True)
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
