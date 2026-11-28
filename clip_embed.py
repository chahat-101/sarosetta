#!/usr/bin/env python3
"""Frozen OpenAI CLIP ViT-L/14 embeddings for the reBEN 20 m subset, per PREREG.md.

Reads ~/data/sarosetta_20m, keeping every row of every split so the output
arrays stay aligned with idx in meta.parquet. Preprocessing per PREREG:
each band clipped to its train p1/p99 (norm_stats.json) and scaled to [0, 1],
then resized 60 -> 224 bicubic (no centre crop) and normalised with the CLIP
mean/std.

Outputs to ~/data/clip_l14, all L2-normalised float16:
  {split}_optical.npy  train, validation, test   CLIP on s2_rgb (B04, B03, B02)
  {split}_sar_raw.npy  validation, test          CLIP on the s1_20m false colour
                                                   (VV, VH, VV - VH in dB)
  text.npy             (19, 768)                 "a satellite image of {class}."

Sanity checks on validation only, valid patches only (test labels are never
touched): zero-shot sample-wise mAP and macro class-wise retrieval AP for
optical and raw SAR.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import open_clip
from sklearn.metrics import average_precision_score, label_ranking_average_precision_score

DATA_DIR = Path("~/data/sarosetta_20m").expanduser()
OUT_DIR = Path("~/data/clip_l14").expanduser()
SPLITS = ("train", "validation", "test")
SAR_SPLITS = ("validation", "test")
BATCH = 256
IM_SIZE = 224
DTYPE = np.float16

# Channel order of the stored arrays (PREREG: S2 RGB is B04, B03, B02;
# S1 false colour is VV, VH, VV - VH, the last in dB).
S2_KEYS = ("B04", "B03", "B02")
SAR_KEYS_S1 = ("VV", "VH")
SAR_KEY_VMVH = "VV-VH"


def band_bounds(stats, keys):
    lo = np.array([stats[k]["p1"] for k in keys], dtype=np.float32)
    hi = np.array([stats[k]["p99"] for k in keys], dtype=np.float32)
    return lo[:, None, None], hi[:, None, None]


def clip_scale(x, lo, hi):
    """Clip to p1/p99 per band and scale to [0, 1]."""
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def load_split_meta():
    """Return per-split idx/valid frames and assert array alignment with idx."""
    meta = pd.read_parquet(DATA_DIR / "meta.parquet")
    out = {}
    for split in SPLITS:
        m = meta[meta["split"] == split].sort_values("idx")
        idx = m["idx"].to_numpy()
        assert np.array_equal(idx, np.arange(len(m))), f"{split}: idx is not 0..n-1"
        out[split] = m
    return out


class Clip:
    def __init__(self):
        # 'ViT-L-14-quickgelu' + 'openai' is the faithful OpenAI config; plain
        # 'ViT-L-14' would load the OpenAI weights into a nn.GELU model
        # (open_clip warns about the QuickGELU mismatch) and shift embeddings.
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14-quickgelu", pretrained="openai"
        )
        self.model = model.cuda().eval().half()
        for p in self.model.parameters():
            p.requires_grad_(False)
        norm = next(t for t in preprocess.transforms
                     if isinstance(t, torch.nn.Module) and t.__class__.__name__ == "Normalize")
        self.mean = torch.tensor(norm.mean).view(1, 3, 1, 1).cuda()
        self.std = torch.tensor(norm.std).view(1, 3, 1, 1).cuda()
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")

    def encode(self, gen, n):
        """Encode batches of [0, 1] float32 (B, 3, 60, 60); returns (n, 768) f16, L2-normalised."""
        out = np.empty((n, 768), dtype=DTYPE)
        for i, xb in enumerate(gen):
            xb = F.interpolate(xb.cuda(), size=IM_SIZE, mode="bicubic",
                               align_corners=False, antialias=False)
            xb = ((xb - self.mean) / self.std).half()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                eb = self.model.encode_image(xb).float()
            eb = F.normalize(eb, dim=-1)
            out[i * BATCH: i * BATCH + len(xb)] = eb.cpu().numpy().astype(DTYPE)
        return out

    def encode_text(self, prompts):
        toks = self.tokenizer(prompts).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            eb = self.model.encode_text(toks).float()
        return F.normalize(eb, dim=-1).cpu().numpy().astype(DTYPE)


def batch_gen(arr, lo, hi):
    """Yield [0, 1] float32 torch tensors of shape (B, 3, 60, 60)."""
    for i in range(0, len(arr), BATCH):
        yield torch.from_numpy(
            np.ascontiguousarray(clip_scale(arr[i:i + BATCH].astype(np.float32), lo, hi))
        )


def sar_batch_gen(arr, lo, hi):
    """Same, building the false colour (VV, VH, VV - VH) from the 2-band dB array."""
    for i in range(0, len(arr), BATCH):
        b = arr[i:i + BATCH].astype(np.float32)
        x = np.stack([b[:, 0], b[:, 1], b[:, 0] - b[:, 1]], axis=1)
        yield torch.from_numpy(np.ascontiguousarray(clip_scale(x, lo, hi)))


def baselines(labels, n_classes, meta_split):
    """Reference values for the sanity checks (validation, valid patches only).

    (i) random label ranking: independent random scores per image and label,
        averaged over 100 permutations with RandomState(0);
    (ii) train label-frequency prior: every image gets the same ranking,
        ordered by label frequency over valid train patches;
    (iii) class-wise retrieval AP under a random image ranking, which equals
        each class's prevalence in the eval set; macro over classes present.
    """
    has = labels.sum(axis=1) > 0
    y = labels[has]
    rng = np.random.RandomState(0)
    rand_map = float(np.mean([
        label_ranking_average_precision_score(y, rng.rand(len(y), n_classes))
        for _ in range(100)
    ]))
    tr = meta_split["train"]
    tvalid = tr["valid"].to_numpy(dtype=bool)
    tlabels = np.load(DATA_DIR / "train" / "labels.npy").astype(np.int64)[tvalid]
    freq = tlabels.mean(axis=0)
    prior_map = float(label_ranking_average_precision_score(
        y, np.broadcast_to(freq, y.shape)))
    present = labels.sum(axis=0) > 0
    prevalence = labels[:, present].mean(axis=0)
    return rand_map, prior_map, float(prevalence.mean())


def sanity_checks(text, meta_split):
    """Validation only, valid patches only. Test labels are never touched."""
    val = meta_split["validation"]
    valid = val["valid"].to_numpy(dtype=bool)
    labels = np.load(DATA_DIR / "validation" / "labels.npy").astype(np.int64)[valid]
    text = text.astype(np.float32)

    print("\nSanity checks (validation, valid patches only)")
    print(f"  valid patches: {int(valid.sum())} of {len(val)}")
    nolab = labels.sum(axis=1) == 0
    if nolab.any():
        print(f"  patches with no labels (excluded from sample-wise mAP): {int(nolab.sum())}")
    classes = json.loads((DATA_DIR / "labels.json").read_text())

    results = {}
    for name in ("optical", "sar_raw"):
        emb = np.load(OUT_DIR / f"validation_{name}.npy").astype(np.float32)
        sims = emb[valid] @ text.T
        m = ~nolab
        mAP = label_ranking_average_precision_score(labels[m], sims[m])
        present = labels.sum(axis=0) > 0
        aps = np.array([average_precision_score(labels[:, c], sims[:, c])
                        for c in range(len(classes)) if present[c]])
        results[name] = (mAP, aps.mean(), aps, present)

    rand_map, prior_map, rand_ap = baselines(labels, len(classes), meta_split)

    print(f"  sample-wise mAP (over {int((~nolab).sum())} patches with >= 1 label):")
    print(f"    CLIP optical                             {results['optical'][0]:.4f}")
    print(f"    CLIP raw SAR                             {results['sar_raw'][0]:.4f}")
    print(f"    random label ranking (100 perms, seed 0) {rand_map:.4f}")
    print(f"    train label-frequency prior              {prior_map:.4f}")
    print(f"  class-wise retrieval AP (macro, {int(results['optical'][3].sum())} classes present):")
    print(f"    CLIP optical                             {results['optical'][1]:.4f}")
    print(f"    CLIP raw SAR                             {results['sar_raw'][1]:.4f}")
    print(f"    random image ranking (= class prevalence) {rand_ap:.4f}")

    print("\n  per-class retrieval AP (classes present in validation):")
    print("     class                                    optical  sar_raw")
    for c, cls in enumerate(classes):
        if not results["optical"][3][c]:
            continue
        print(f"  {c:2d}  {cls[:44]:<44s}  {results['optical'][2][c]:.4f}   {results['sar_raw'][2][c]:.4f}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanity-only", action="store_true",
                        help="skip embedding and rerun the validation sanity checks "
                             "from the saved .npy files (test labels are never touched)")
    args = parser.parse_args()
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())
    classes = json.loads((DATA_DIR / "labels.json").read_text())
    meta_split = load_split_meta()

    opt_lo, opt_hi = band_bounds(stats["s2_rgb"], S2_KEYS)
    sar_stats = {**{k: stats["s1_20m"][k] for k in SAR_KEYS_S1},
                 SAR_KEY_VMVH: stats["s1_20m_vv_minus_vh"][SAR_KEY_VMVH]}
    sar_lo, sar_hi = band_bounds(sar_stats, ("VV", "VH", SAR_KEY_VMVH))

    print("Loading OpenAI CLIP ViT-L/14 (open_clip, quickgelu, frozen, fp16, cuda)")
    clip = Clip() if not args.sanity_only else None

    if args.sanity_only:
        sanity_checks(np.load(OUT_DIR / "text.npy"), meta_split)
        return

    prompts = [f"a satellite image of {c}." for c in classes]
    text = clip.encode_text(prompts)
    np.save(OUT_DIR / "text.npy", text)
    print(f"text.npy: {text.shape} {text.dtype}  prompt example: {prompts[0]!r}")

    timings = {}
    for split in SPLITS:
        t = time.time()
        arr = np.load(DATA_DIR / split / "s2_rgb.npy", mmap_mode="r")
        assert len(arr) == len(meta_split[split])
        emb = clip.encode(batch_gen(arr, opt_lo, opt_hi), len(arr))
        np.save(OUT_DIR / f"{split}_optical.npy", emb)
        timings[f"{split} optical"] = time.time() - t
        print(f"{split}_optical.npy: {emb.shape} {emb.dtype}  ({timings[f'{split} optical']:.1f}s)")

    for split in SAR_SPLITS:
        t = time.time()
        arr = np.load(DATA_DIR / split / "s1_20m.npy", mmap_mode="r")
        assert len(arr) == len(meta_split[split])
        emb = clip.encode(sar_batch_gen(arr, sar_lo, sar_hi), len(arr))
        np.save(OUT_DIR / f"{split}_sar_raw.npy", emb)
        timings[f"{split} sar_raw"] = time.time() - t
        print(f"{split}_sar_raw.npy: {emb.shape} {emb.dtype}  ({timings[f'{split} sar_raw']:.1f}s)")

    sanity_checks(text, meta_split)

    print(f"\nTotal run time: {time.time() - t_start:.1f}s")
    print(f"Outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
