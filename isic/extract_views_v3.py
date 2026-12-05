"""v3 Step 2: ConvNeXt-Base features of 8 augmented views per image.

Dermoscopy images have no "up" or "left", so the 8 views are the 8 flips and
90-degree rotations of the image (identity, 3 rotations, and the same 4 after a
horizontal flip). They are deterministic, so every run sees the same views.

Later, each training image's gradient is averaged over its 8 views BEFORE
clipping ("augmentation multiplicity"). The image still counts once in the
privacy accounting, so this adds augmentation at no privacy cost.

Run on Kaggle with GPU and Internet ON:
    python -m isic.extract_views_v3 --out /kaggle/working/v3_step2/convnext_base_views.npz

Output (float16 to save space):
    Xtr (N, 8, 1024), ytr, ctr   train views, labels, centre ids
    Xte (M, 8, 1024), yte, cte   test views (view 0 = the plain image)
"""
import argparse
import os
import time

import numpy as np
import timm
import torch
from datasets import load_dataset
from timm.data import create_transform, resolve_model_data_config

from isic.extract_features_v3 import BACKBONES, Images

N_VIEWS = 8


def dihedral_views(x):
    """x: (B, 3, H, W) -> list of 8 tensors: 4 rotations, then 4 rotations of the flipped image."""
    views = [torch.rot90(x, k, dims=(2, 3)) for k in range(4)]
    xf = torch.flip(x, dims=(3,))
    views += [torch.rot90(xf, k, dims=(2, 3)) for k in range(4)]
    return views


@torch.no_grad()
def extract(split, net, tf, device, batch_size, workers, limit=None):
    if limit:
        split = split.select(range(min(limit, len(split))))
    dl = torch.utils.data.DataLoader(Images(split, tf), batch_size=batch_size,
                                     num_workers=workers, shuffle=False, pin_memory=True)
    feats, labels, centers, t0, n = [], [], [], time.time(), 0
    for b, (x, y, c) in enumerate(dl):
        x = x.to(device, non_blocking=True)
        B = x.shape[0]
        # all 8 views in ONE forward pass, as contiguous channels-last tensors
        xv = torch.cat([v.contiguous() for v in dihedral_views(x)])  # (8B, 3, H, W)
        xv = xv.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            f = net(xv)                                                # (8B, D)
        f = f.float().view(N_VIEWS, B, -1).permute(1, 0, 2)          # (B, 8, D)
        feats.append(f.cpu().numpy().astype(np.float16))
        labels.append(y.numpy())
        centers.append(c.numpy())
        n += B
        if (b + 1) % 10 == 0 or b == 0:
            dt = time.time() - t0
            print(f"  {n}/{len(split)} images, {dt:.0f}s, {n / dt:.1f} images/s "
                  f"(~{(len(split) - n) / max(n / dt, 1e-9) / 60:.0f} min left)", flush=True)
    return (np.concatenate(feats), np.concatenate(labels).astype(np.int64),
            np.concatenate(centers).astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="convnext_base")
    ap.add_argument("--reference", default=None,
                    help="step-1 features of the same backbone: view 0 must match them")
    ap.add_argument("--batch-size", type=int, default=32, help="images per batch (x8 views on the GPU)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speed-test", type=int, default=0,
                    help="only time this many train images, print the speed and stop")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    torch.backends.cudnn.benchmark = True
    spec = BACKBONES[args.backbone]
    net = timm.create_model(spec["timm"], pretrained=True, num_classes=0, **spec["kw"]).eval().to(device)
    net = net.to(memory_format=torch.channels_last)
    cfg = resolve_model_data_config(net)
    if args.backbone == "dinov2_b":
        cfg["input_size"] = (3, 224, 224)
    tf = create_transform(**cfg, is_training=False)
    print(args.backbone, spec["timm"], cfg["input_size"], flush=True)

    ds = load_dataset("flwrlabs/fed-isic2019")
    if args.speed_test:
        t0 = time.time()
        extract(ds["train"], net, tf, device, args.batch_size, args.workers, limit=args.speed_test)
        rate = args.speed_test / (time.time() - t0)
        total = len(ds["train"]) + len(ds["test"])
        print(f"SPEED TEST: {rate:.1f} images/s -> full run about {total / rate / 60:.0f} min", flush=True)
        return
    out = {}
    for split, tag in [("train", "tr"), ("test", "te")]:
        print(f"extracting {split} ({N_VIEWS} views per image) ...", flush=True)
        X, y, c = extract(ds[split], net, tf, device, args.batch_size, args.workers)
        out[f"X{tag}"], out[f"y{tag}"], out[f"c{tag}"] = X, y, c

    if args.reference:
        ref = np.load(args.reference)
        for tag in ["tr", "te"]:
            assert np.array_equal(out[f"y{tag}"], ref[f"y{tag}"]), "image order differs from step 1"
            a = out[f"X{tag}"][:, 0].astype(np.float32)
            b = ref[f"X{tag}"]
            cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            print(f"check {tag}: view 0 vs step-1 features, cosine min {cos.min():.4f} mean {cos.mean():.5f}")
            assert cos.min() > 0.99, "view 0 does not match the step-1 features"

    np.savez_compressed(args.out, **out)
    print("saved", args.out, {k: v.shape for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
