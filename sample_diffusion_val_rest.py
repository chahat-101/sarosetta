#!/usr/bin/env python3
"""H7 (prereg/addendum_2.md, "Probe data"): sample the diffusion model on the
valid validation patches NOT already in diffusion_validation_idx.npy, with
exactly the addendum-1 protocol, and write the rest-only outputs to
--out-dir (default /tmp/opencode/diffusion_val_rest).

Protocol (addendum 1 / prereg/addendum_diffusion.md, "Sampling"), identical
to train_diffusion.py --sample: EMA weights from ~/ckpt/diffusion/ema_final.pt,
fallback UNet, DDIM 50 steps, eta 0, 4 samples per patch; sample k uses torch
seed 1000 + k for its initial noise, consumed batch-by-batch (batch 64) in
fixed ascending-patch order. Outputs float16:
diffusion_validation_rest_{idx,samples,mean,std}.npy.

The merge into diffusion_validation_full_* is done by merge_diffusion_full.py.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from train_diffusion import (CHANNELS_FALLBACK, CKPT_DIR, DDIM_STEPS, EMA_DECAY,
                             N_SAMPLES, PAD, SAMPLE_BATCH, SAMPLE_DIR,
                             build_unet, ddim_sample, make_ddim, to01)
from train_pix2pix import load_split, valid_idx

DATA_DIR = Path("~/data/sarosetta_20m").expanduser()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="/tmp/opencode/diffusion_val_rest",
                   help="rest-only intermediates (merged separately)")
    return p.parse_args()


def main(out_dir):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    out_dir = Path(out_dir)
    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())

    existing = np.load(SAMPLE_DIR / "diffusion_validation_idx.npy")
    all_rows = valid_idx(DATA_DIR, "validation")
    assert np.isin(existing, all_rows).all(), "existing idx outside valid rows"
    rows = np.setdiff1d(all_rows, existing)  # ascending
    print(f"existing sampled: {len(existing):,}; remaining: {len(rows):,} "
          f"(valid validation total {len(all_rows):,})", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    sar_np, _, _ = load_split(DATA_DIR, "validation", rows, stats)
    sar = torch.from_numpy(sar_np)

    unet = build_unet(CHANNELS_FALLBACK).to(device).eval()
    ema_path = CKPT_DIR / "ema_final.pt"
    unet.load_state_dict(torch.load(ema_path, map_location="cpu"))
    print(f"EMA weights from {ema_path}", flush=True)

    ddim = make_ddim()
    n = len(rows)
    samples = np.empty((n, N_SAMPLES, 3, 60, 60), dtype=np.float16)
    t0 = time.time()
    for s in range(0, n, SAMPLE_BATCH):
        sar_b = sar[s:s + SAMPLE_BATCH].to(device)
        with torch.no_grad():
            x = ddim_sample(unet, sar_b, ddim, steps=DDIM_STEPS, n_samples=N_SAMPLES,
                            device=device)
        x = to01(x.cpu().numpy())[..., PAD:-PAD, PAD:-PAD]
        samples[s:s + len(sar_b)] = x.transpose(1, 0, 2, 3, 4).astype(np.float16)
        if (s // SAMPLE_BATCH) % 20 == 0:
            done = s + len(sar_b)
            rate = done / (time.time() - t0)
            eta = (n - done) / max(rate, 1e-9) / 60
            print(f"  {done:6d}/{n}  {rate:.1f} patches/s  eta {eta:.0f} min", flush=True)
    dt = time.time() - t0

    mean = np.clip(samples.astype(np.float32).mean(axis=1), 0.0, 1.0).astype(np.float16)
    std = samples.astype(np.float32).std(axis=1, ddof=0).astype(np.float16)
    np.save(out_dir / "diffusion_validation_rest_idx.npy", rows.astype(np.int64))
    np.save(out_dir / "diffusion_validation_rest_samples.npy", samples)
    np.save(out_dir / "diffusion_validation_rest_mean.npy", mean)
    np.save(out_dir / "diffusion_validation_rest_std.npy", std)
    print(f"rest: {n} patches in {dt / 60:.1f} min ({n / dt:.1f} patches/s); "
          f"mean range [{mean.min():.3f}, {mean.max():.3f}]; "
          f"std range [{std.min():.3f}, {std.max():.3f}]", flush=True)
    print(f"wrote {out_dir / 'diffusion_validation_rest_'}{{idx,samples,mean,std}}.npy",
          flush=True)


if __name__ == "__main__":
    main(parse_args().out_dir)
