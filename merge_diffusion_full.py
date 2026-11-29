#!/usr/bin/env python3
"""H7 (prereg/addendum_2.md): merge the addendum-1 diffusion validation
subset (3,000) with the rest-run (9,086) into
diffusion_validation_full_{idx,samples,mean,std}.npy covering all 12,086
valid validation patches, then CLIP-embed the full validation means into
~/data/clip_l14/validation_diffusion.npy, aligned by idx (rows without a
sample stay zero; downstream readers index with the valid mask anyway).

Embedding follows the study's convention for translations (eval_translation
h1_clip / eval_zeroshot embed_route1_members): the means are already in
[0, 1], so they go straight into clip_embed.Clip.encode -- no p1/p99
rescale, bicubic 60 -> 224, CLIP mean/std, L2-normalised float16.

usage: python3 merge_diffusion_full.py [--rest-dir DIR] [--no-embed]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_diffusion import SAMPLE_DIR
from train_pix2pix import valid_idx
from clip_embed import BATCH as CLIP_BATCH, Clip, DATA_DIR, OUT_DIR as CLIP_DIR

REST_DIR = Path("/tmp/opencode/diffusion_val_rest")


def merge(rest_dir):
    ex_idx = np.load(SAMPLE_DIR / "diffusion_validation_idx.npy")
    ex_samples = np.load(SAMPLE_DIR / "diffusion_validation_samples.npy")
    ex_mean = np.load(SAMPLE_DIR / "diffusion_validation_mean.npy")
    ex_std = np.load(SAMPLE_DIR / "diffusion_validation_std.npy")
    r_idx = np.load(rest_dir / "diffusion_validation_rest_idx.npy")
    r_samples = np.load(rest_dir / "diffusion_validation_rest_samples.npy")
    r_mean = np.load(rest_dir / "diffusion_validation_rest_mean.npy")
    r_std = np.load(rest_dir / "diffusion_validation_rest_std.npy")

    all_rows = valid_idx(DATA_DIR, "validation")
    full_idx = np.sort(np.concatenate([ex_idx, r_idx]))
    assert np.array_equal(full_idx, all_rows), "merged idx != all valid validation rows"
    n = len(full_idx)
    print(f"merging {len(ex_idx):,} + {len(r_idx):,} -> {n:,} valid validation patches")

    pos_ex = np.searchsorted(full_idx, ex_idx)
    pos_r = np.searchsorted(full_idx, r_idx)
    samples = np.empty((n, 4, 3, 60, 60), np.float16)
    mean = np.empty((n, 3, 60, 60), np.float16)
    std = np.empty((n, 3, 60, 60), np.float16)
    samples[pos_ex] = ex_samples
    samples[pos_r] = r_samples
    mean[pos_ex] = ex_mean
    mean[pos_r] = r_mean
    std[pos_ex] = ex_std
    std[pos_r] = r_std
    # the addendum-1 rows must survive the merge verbatim
    assert np.array_equal(samples[pos_ex], ex_samples)
    assert np.array_equal(mean[pos_ex], ex_mean)
    assert np.array_equal(std[pos_ex], ex_std)

    # mean/std consistency with the merged samples (all rows)
    f32 = samples.astype(np.float32)
    assert np.allclose(np.clip(f32[pos_ex].mean(axis=1), 0, 1).astype(np.float16),
                       mean[pos_ex], atol=2e-3)
    assert np.allclose(f32.std(axis=1, ddof=0).astype(np.float16), std, atol=2e-3)

    np.save(SAMPLE_DIR / "diffusion_validation_full_idx.npy", full_idx.astype(np.int64))
    np.save(SAMPLE_DIR / "diffusion_validation_full_samples.npy", samples)
    np.save(SAMPLE_DIR / "diffusion_validation_full_mean.npy", mean)
    np.save(SAMPLE_DIR / "diffusion_validation_full_std.npy", std)
    print(f"wrote {SAMPLE_DIR}/diffusion_validation_full_{{idx,samples,mean,std}}.npy")
    print(f"  mean range [{mean.min():.3f}, {mean.max():.3f}]  "
          f"std range [{std.min():.3f}, {std.max():.3f}]")
    return full_idx, mean


def embed(full_idx, mean):
    """CLIP on the diffusion validation means -> (n_rows, 768) f16, idx-aligned."""
    n = len(full_idx)
    clip = Clip()

    def gen():
        for i in range(0, n, CLIP_BATCH):
            b = np.array(mean[i:i + CLIP_BATCH], dtype=np.float32)
            yield torch.from_numpy(np.ascontiguousarray(b))

    emb_valid = clip.encode(gen(), n)
    n_rows = len(np.load(DATA_DIR / "validation" / "labels.npy", mmap_mode="r"))
    emb = np.zeros((n_rows, 768), np.float16)
    emb[full_idx] = emb_valid
    out = CLIP_DIR / "validation_diffusion.npy"
    np.save(out, emb)
    norms = np.linalg.norm(emb_valid.astype(np.float32), axis=1)
    print(f"wrote {out}  rows {n_rows:,}, sampled {n:,}, "
          f"norm range [{norms.min():.4f}, {norms.max():.4f}]")

    # printed sanity only (exploratory): semantic fidelity vs real optical
    opt = np.load(CLIP_DIR / "validation_optical.npy").astype(np.float32)[full_idx]
    fid = (emb_valid.astype(np.float32) * opt).sum(1)
    print(f"sanity: cosine(diffusion mean, real optical) over the {n:,} patches: "
          f"mean {fid.mean():.4f}  p5 {np.percentile(fid, 5):.4f}  "
          f"p50 {np.percentile(fid, 50):.4f}  p95 {np.percentile(fid, 95):.4f}")
    del clip
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rest-dir", default=str(REST_DIR))
    ap.add_argument("--no-embed", action="store_true",
                    help="merge only (CLIP embedding skipped)")
    args = ap.parse_args()
    full_idx, mean = merge(Path(args.rest_dir))
    if not args.no_embed:
        embed(full_idx, mean)


if __name__ == "__main__":
    main()
