#!/usr/bin/env python3
"""Route 2 (PREREG.md): train a SAR encoder straight into frozen CLIP's image space.

timm vit_small_patch16_224 (ImageNet init, num_classes=768, linear head on the
CLS token); --arch vit_base_patch16_224 is the addendum 3 improvement run
(same recipe, bigger encoder). Input: the s1 false colour (VV, VH, VV-VH), each band clipped to
its train p1/p99 in norm_stats.json (s1_20m_vv_minus_vh for VV-VH, at both
resolutions, as norm_stats.json has no 10 m VV-VH entry) and scaled to [0, 1],
bicubic resize H->224 on the GPU from in-RAM tensors, then the model's
ImageNet mean/std. Target: ~/data/clip_l14/train_optical.npy (same row order
as idx). Loss: 1 - cosine(student, target). No labels are used in training.

AdamW 3e-4, weight decay 0.05, batch 128, 30 epochs, per-step cosine schedule
(no warmup), no augmentation, bf16 autocast, valid train patches only, last
checkpoint only. Checkpoint every epoch to ~/ckpt/route2/{run}/last.pt
(atomic, auto-resumed). Subsets for --frac are nested: drawn once from
RandomState(0), so the 25% set sits inside the 50% set.

At the end, writes L2-normalised float16 embeddings {validation,test}.npy for
every row (aligned with idx) to the run dir, and reports validation sample-wise
mAP (valid patches, labels used for reporting only, test labels never touched).
W&B offline logging, project sarosetta.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import label_ranking_average_precision_score
import wandb

DATA_DIR = Path("~/data/sarosetta_20m").expanduser()
CLIP_DIR = Path("~/data/clip_l14").expanduser()
CKPT_ROOT = Path("~/ckpt/route2").expanduser()

LR = 3e-4
WD = 0.05
BATCH = 128
EVAL_BATCH = 256
EPOCHS = 30
IM_SIZE = 224
VMVH_KEY = "VV-VH"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=1.0, choices=(1.0, 0.5, 0.25))
    p.add_argument("--s1", choices=("20m", "10m"), default="20m",
                   help="10 m resizes 120->224; exploratory only")
    p.add_argument("--epochs", type=int, default=EPOCHS, help="smoke/bench override")
    p.add_argument("--limit", type=int, default=0, help="cap on train patches (smoke/bench only)")
    p.add_argument("--arch", default="vit_small_patch16_224",
                   help="timm ViT; addendum 3 improvement run: vit_base_patch16_224")
    p.add_argument("--name", default=None, help="override run directory name")
    return p.parse_args()


def band_bounds(entries, keys):
    lo = np.array([entries[k]["p1"] for k in keys], dtype=np.float32)[:, None, None]
    hi = np.array([entries[k]["p99"] for k in keys], dtype=np.float32)[:, None, None]
    return lo, hi


def s1_bounds(stats, s1):
    """(lo, hi) per channel for (VV, VH, VV-VH)."""
    entries = {
        "VV": stats[f"s1_{s1}"]["VV"],
        "VH": stats[f"s1_{s1}"]["VH"],
        # no s1_10m_vv_minus_vh in norm_stats.json; the prereg stats for VV-VH
        VMVH_KEY: stats["s1_20m_vv_minus_vh"][VMVH_KEY],
    }
    return band_bounds(entries, ("VV", "VH", VMVH_KEY))


def false_color(src, lo, hi, idx=None):
    """(N,2,H,W) dB -> (N,3,H,W) in [0, 1]: VV, VH, VV-VH, clipped to p1/p99.

    idx selects rows (mmap-friendly, chunked); output row j maps to src[idx[j]].
    """
    n = len(src) if idx is None else len(idx)
    out = np.empty((n, 3) + src.shape[2:], dtype=np.float32)
    step = 2048
    for i in range(0, n, step):
        rows = np.arange(i, min(i + step, n)) if idx is None else idx[i:i + step]
        b = np.asarray(src[rows], dtype=np.float32)
        x = np.stack([b[:, 0], b[:, 1], b[:, 0] - b[:, 1]], axis=1)
        out[i:i + len(rows)] = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return out


def to_model_input(xb, mean, std):
    """(B,3,H,W) [0,1] on GPU -> bicubic 224 -> model-normalised."""
    xb = F.interpolate(xb.cuda(), size=IM_SIZE, mode="bicubic",
                       align_corners=False, antialias=False)
    return (xb - mean) / std


def val_sample_map(run_dir):
    """Validation sample-wise mAP (valid patches; reporting only)."""
    text = np.load(CLIP_DIR / "text.npy").astype(np.float32)
    emb = np.load(run_dir / "validation.npy").astype(np.float32)
    meta = pd.read_parquet(DATA_DIR / "meta.parquet")
    val = meta[meta["split"] == "validation"].sort_values("idx")
    valid = val["valid"].to_numpy(dtype=bool)
    labels = np.load(DATA_DIR / "validation" / "labels.npy").astype(np.int64)[valid]
    sims = emb[valid] @ text.T
    has = labels.sum(axis=1) > 0
    return float(label_ranking_average_precision_score(labels[has], sims[has]))


def main():
    args = parse_args()
    name = args.name or f"seed{args.seed}_frac{args.frac}_s1-{args.s1}" + (
        "" if args.arch == "vit_small_patch16_224" else f"-{args.arch}")
    run_dir = CKPT_ROOT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run: {name}  dir: {run_dir}  arch: {args.arch}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())
    lo, hi = s1_bounds(stats, args.s1)

    # Train data: valid train patches only; targets in idx row order.
    meta = pd.read_parquet(DATA_DIR / "meta.parquet")
    tr = meta[meta["split"] == "train"].sort_values("idx").reset_index(drop=True)
    v_idx = np.flatnonzero(tr["valid"].to_numpy(dtype=bool))
    perm = np.random.RandomState(0).permutation(len(v_idx))  # drawn once; nested across frac
    sel = v_idx[perm[:round(args.frac * len(v_idx))]]
    if args.limit:
        sel = sel[:args.limit]

    imgs = np.load(DATA_DIR / "train" / f"s1_{args.s1}.npy", mmap_mode="r")
    X = false_color(imgs, lo, hi, sel)  # in RAM, [0, 1]
    del imgs
    T = np.load(CLIP_DIR / "train_optical.npy")[sel].astype(np.float32)  # same row order
    n = len(sel)
    print(f"train patches: {n} (frac {args.frac}, limit {args.limit or '-'})")

    model = timm.create_model(args.arch, pretrained=True, num_classes=768).cuda()
    cfg = model.pretrained_cfg if hasattr(model, "pretrained_cfg") else model.default_cfg
    mean = torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1).cuda()
    std = torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1).cuda()
    print(f"normalisation from timm config: mean {tuple(cfg['mean'])} std {tuple(cfg['std'])}")

    os.environ.setdefault("WANDB_MODE", "offline")
    wandb.init(project="sarosetta", name=name, mode="offline", dir=str(run_dir),
               config={**vars(args), "batch": BATCH, "lr": LR, "weight_decay": WD})

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    last = run_dir / "last.pt"
    start_epoch, step = 0, 0
    if last.exists():
        ckpt = torch.load(last, map_location="cuda")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch, step = ckpt["epoch"], ckpt["step"]
        print(f"resumed {last.name}: epoch {start_epoch}, step {step}")

    total_steps = args.epochs * math.ceil(n / BATCH)
    logf = open(run_dir / "log.jsonl", "a")
    for epoch in range(start_epoch, args.epochs):
        order = np.random.RandomState(args.seed * 100_000 + epoch).permutation(n)
        model.train()
        t0 = time.time()
        losses = []
        for i in range(0, n, BATCH):
            b = order[i:i + BATCH]
            lr = LR * 0.5 * (1.0 + math.cos(math.pi * min(step / total_steps, 1.0)))
            for g in opt.param_groups:
                g["lr"] = lr
            xb = to_model_input(torch.from_numpy(X[b]).cuda(non_blocking=True), mean, std)
            tb = torch.from_numpy(T[b]).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
                loss = (1.0 - F.cosine_similarity(out.float(), tb, dim=-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            lv = float(loss.item())
            if not math.isfinite(lv):
                raise RuntimeError(f"non-finite loss at step {step}, epoch {epoch + 1}")
            losses.append(lv)
            if step % 50 == 0:
                wandb.log({"train/loss": lv, "train/lr": lr}, step=step)

        rec = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "lr_end": lr,
               "sec": round(time.time() - t0, 1), "step": step,
               "gpu_mb": round(torch.cuda.max_memory_reserved() / 1e6)}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(f"epoch {epoch + 1}/{args.epochs}  loss {rec['loss']:.4f}  "
              f"lr {lr:.2e}  {rec['sec']}s  gpu {rec['gpu_mb']} MB")
        wandb.log({"epoch/loss": rec["loss"], "epoch": epoch + 1}, step=step)
        # atomic replace: a kill can never corrupt last.pt
        tmp = run_dir / "last.pt.tmp"
        torch.save({"epoch": epoch + 1, "step": step,
                    "model": model.state_dict(), "opt": opt.state_dict()}, tmp)
        os.replace(tmp, last)
    logf.close()

    # Embeddings for every row of validation and test, aligned with idx.
    model.eval()
    for split in ("validation", "test"):
        arr = np.load(DATA_DIR / split / f"s1_{args.s1}.npy", mmap_mode="r")
        emb = np.empty((len(arr), model.head.out_features), dtype=np.float16)
        with torch.no_grad():
            for i in range(0, len(arr), EVAL_BATCH):
                b = false_color(arr[i:i + EVAL_BATCH], lo, hi)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = model(to_model_input(torch.from_numpy(b).cuda(), mean, std)).float()
                e = F.normalize(e, dim=-1)
                emb[i:i + len(b)] = e.cpu().numpy().astype(np.float16)
        np.save(run_dir / f"{split}.npy", emb)
        print(f"{split}.npy: {emb.shape} {emb.dtype}")

    mAP = val_sample_map(run_dir)
    print(f"validation sample-wise mAP: {mAP:.4f}")
    wandb.log({"val/sample_map": mAP})
    wandb.finish()


if __name__ == "__main__":
    main()
