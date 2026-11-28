#!/usr/bin/env python3
"""Conditional DDPM diffusion for SAR -> RGB translation, per prereg/addendum_diffusion.md.

Protocol (addendum, "Model"):
  - Palette/SR3-style conditional DDPM in pixel space at 64x64 (60x60
    reflect-padded 2 px, cropped back for all metrics). Input: noisy RGB (3)
    concatenated with SAR VV, VH (2). Same preprocessing, train split and
    invalid-patch rule as train_pix2pix (functions imported from there):
    train p1/p99 clip, scaled to [-1, 1]. No augmentation.
  - diffusers UNet2DModel, block channels (128, 256, 256, 512), 2 res blocks
    per level, self-attention at 16x16 and 8x8 (attention_head_dim 8, the
    diffusers default). Fallback channels (96, 192, 192, 384) exist behind
    --unet fallback and are used only if the benchmark runs < 2.5 it/s.
  - 1000-step cosine (squaredcos_cap_v2) DDPMScheduler, epsilon prediction,
    plain MSE. AdamW lr 1e-4, weight decay 0, 1,000 warmup steps then constant,
    batch 64, bf16 autocast, grad clip 1.0, EMA decay 0.9999. EMA weights from
    the last step are used. No checkpoint selection. Training seed 0.
  - Length: N steps, from the addendum rule N = floor(it/s x 36,000 s,
    10,000) capped at 200,000, recorded in the addendum before launch.

Checkpoints: ~/ckpt/diffusion/last.pt every 30 minutes of training (and at
--save-every-steps if set, and at the end), written atomically, containing
model, EMA, optimiser, scheduler config, step, data position and torch/numpy/
python RNG states. Auto-resumed. After each save, the checkpoint is copied to
gs://sarosetta-chahat/ckpt/diffusion/last.pt with gcloud storage cp (disable
with --no-gcs for smoke tests). When training completes, the final EMA
weights are written to ~/ckpt/diffusion/ema_final.pt.

Logging: W&B offline, project sarosetta, run "diffusion". Loss every 100
steps. Every 5,000 steps: a grid of 8 fixed validation patches (RandomState(0),
logging only): SAR | 2 EMA samples (25 DDIM steps) | target.

Sampling (addendum, "Sampling"): DDIM, 50 steps, eta = 0, 4 samples per
patch; sample k uses torch seed 1000 + k for its initial noise, consumed in
fixed patch order. Translation = mean of the 4 samples clipped to [0, 1];
uncertainty = per-pixel std across the 4 samples. Outputs (float16,
~/data/translations, diffusion_ prefix to sit next to the pix2pix files):
diffusion_{split}_idx.npy (sampled rows), diffusion_{split}_samples.npy
(n, 4, 3, 60, 60) in [0, 1], diffusion_{split}_mean.npy clipped,
diffusion_{split}_std.npy per-channel. Test: all valid patches, or a
RandomState(0) subset of 6,000 (--sample-limit 6000) if the timing
projection exceeds 2 h (benchmark projects 1.74 h, so all patches are used).
Validation: a RandomState(0) subset of 3,000, only for H6 thresholds.

Modes:
  default           train
  --sample          sample with the EMA weights (from ema_final.pt if it
                    exists, else the EMA in last.pt)
  --benchmark       timing only: --bench-steps train steps at batch 64 with
                    the main config, then a --bench-sample-patch sampling
                    timing; no checkpoints, no W&B

Smoke/bench helpers (not part of the protocol):
  --limit-train 512 --steps 300 --save-every-steps 150 --log-every 150 --no-gcs
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# train_pix2pix sets the Agg backend on import; import it before pyplot
from train_pix2pix import PAD, load_split, valid_idx

import matplotlib.pyplot as plt
import wandb
from diffusers import DDPMScheduler, DDIMScheduler, UNet2DModel
from diffusers.training_utils import EMAModel

DATA_DIR = Path("~/data/sarosetta_20m").expanduser()
CKPT_DIR = Path("~/ckpt/diffusion").expanduser()
SAMPLE_DIR = Path("~/data/translations").expanduser()  # diffusion_* files, next to pix2pix outputs
GCS_URI = "gs://sarosetta-chahat/ckpt/diffusion/last.pt"

CHANNELS_MAIN = (128, 256, 256, 512)
CHANNELS_FALLBACK = (96, 192, 192, 384)  # only if the benchmark is < 2.5 it/s
DOWN_BLOCKS = ("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D")  # attn at 16, 8
UP_BLOCKS = ("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D")
LAYERS_PER_BLOCK = 2
T_TRAIN = 1000
BETA_SCHED = "squaredcos_cap_v2"  # cosine
LR = 1e-4
WEIGHT_DECAY = 0.0
WARMUP = 1000
BATCH = 64
CLIP_GRAD = 1.0
EMA_DECAY = 0.9999
TRAIN_SEED = 0
DDIM_STEPS = 50
N_SAMPLES = 4
SAMPLE_SEED0 = 1000        # sample k uses torch seed 1000 + k
SAMPLE_BATCH = 64
VAL_SUBSET = 3000
TEST_SUBSET = 6000
SAVE_EVERY_SEC = 30 * 60
LOG_EVERY = 5000
GRID_N = 8
LOSS_EVERY = 100
PADS = ((0, 0), (0, 0), (PAD, PAD), (PAD, PAD))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=0, help="total training steps (N)")
    p.add_argument("--seed", type=int, default=TRAIN_SEED)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--unet", choices=("main", "fallback"), default="main",
                   help="fallback channels only if the benchmark is < 2.5 it/s")
    p.add_argument("--limit-train", type=int, default=0,
                   help="use only the first N valid train patches (smoke tests)")
    p.add_argument("--save-every-steps", type=int, default=0,
                   help="also checkpoint every N steps (smoke tests; default 0 = time-based only)")
    p.add_argument("--log-every", type=int, default=LOG_EVERY,
                   help="image-grid + fixed-val logging cadence, in steps")
    p.add_argument("--no-gcs", action="store_true", help="skip gcloud storage cp after saves")
    # sampling mode
    p.add_argument("--sample", action="store_true", help="sample with the EMA weights and exit")
    p.add_argument("--sample-split", choices=("validation", "test"), default="test")
    p.add_argument("--sample-limit", type=int, default=0,
                   help="subset size; 0 = addendum default (val 3,000 / test all)")
    p.add_argument("--sample-out", default=str(SAMPLE_DIR))
    # benchmark mode
    p.add_argument("--benchmark", action="store_true", help="timing only: no ckpt, no W&B")
    p.add_argument("--bench-steps", type=int, default=200)
    p.add_argument("--bench-warmup", type=int, default=10)
    p.add_argument("--bench-sample-patch", type=int, default=256)
    p.add_argument("--bench-itps-budget", type=float, default=36000.0,
                   help="seconds of training budget for the N rule (addendum: 36,000)")
    return p.parse_args()


def build_unet(channels):
    return UNet2DModel(
        sample_size=64,
        in_channels=3 + 2,   # noisy RGB + SAR VV, VH
        out_channels=3,      # epsilon for RGB
        layers_per_block=LAYERS_PER_BLOCK,
        block_out_channels=channels,
        down_block_types=DOWN_BLOCKS,
        up_block_types=UP_BLOCKS,
    )


def make_ddpm():
    return DDPMScheduler(num_train_timesteps=T_TRAIN, beta_schedule=BETA_SCHED,
                         prediction_type="epsilon")


def make_ddim():
    return DDIMScheduler(num_train_timesteps=T_TRAIN, beta_schedule=BETA_SCHED,
                         prediction_type="epsilon")


def lr_at(step):
    """1e-4 with 1,000 warmup steps then constant (addendum)."""
    return LR * min((step + 1) / WARMUP, 1.0)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_rows(data, split, limit):
    """Rows to sample, in the addendum's fixed order (ascending idx)."""
    rows = valid_idx(data, split)
    n = limit if limit else (VAL_SUBSET if split == "validation" else len(rows))
    if n < len(rows):
        rows = np.sort(np.random.RandomState(0).choice(rows, size=n, replace=False))
    return rows


def ddim_sample(unet, sar_pad, ddim, steps, n_samples, device, seed0=SAMPLE_SEED0):
    """DDIM sample n_samples times for each patch (B,2,64,64) cond, [-1,1] scale.

    Sample k draws its initial noise from a torch generator seeded seed0 + k,
    consumed batch-by-batch in fixed patch order. Returns (n_samples, B,3,64,64).
    """
    unet.eval()
    out = torch.empty(n_samples, len(sar_pad), 3, 64, 64, device=device)
    gens = [torch.Generator(device=device).manual_seed(seed0 + k) for k in range(n_samples)]
    with torch.no_grad():
        for k in range(n_samples):
            x = torch.randn(len(sar_pad), 3, 64, 64, device=device, generator=gens[k])
            ddim.set_timesteps(steps)
            for t in ddim.timesteps:
                tb = t.to(device).unsqueeze(0).expand(len(x))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    eps = unet(torch.cat([x, sar_pad], dim=1), tb).sample
                x = ddim.step(eps.float(), t, x, eta=0.0).prev_sample
            out[k] = x
    return out


def to01(x):
    """[-1,1] -> [0,1] (no clipping here)."""
    return np.clip((x + 1.0) / 2.0, 0.0, 1.0)


def render_grid(sar_raw, samples, target):
    """GRID_N rows: SAR (VV, VH, VV-VH false colour) | 2 EMA samples | target, 60x60."""
    fig, axes = plt.subplots(GRID_N, 4, figsize=(6.4, 1.55 * GRID_N + 0.4))
    for r in range(GRID_N):
        vv, vh = sar_raw[r, 0], sar_raw[r, 1]
        fc = np.stack([vv, vh, vv - vh], axis=-1)
        fc = np.clip((fc - fc.min()) / (fc.max() - fc.min() + 1e-8), 0, 1)
        imgs = [fc, samples[0, r], samples[1, r], target[r]]
        for c, img in enumerate(imgs):
            axes[r, c].imshow(img, vmin=0, vmax=1)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    axes[0, 0].set_title("SAR (VV, VH, VV-VH)", fontsize=8)
    axes[0, 1].set_title("EMA sample 0", fontsize=8)
    axes[0, 2].set_title("EMA sample 1", fontsize=8)
    axes[0, 3].set_title("target", fontsize=8)
    fig.tight_layout()
    return fig


def gcs_upload(path):
    r = subprocess.run(["gcloud", "storage", "cp", str(path), GCS_URI],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"WARNING: gcloud storage cp failed: {r.stderr.strip()}", flush=True)
    return r.returncode == 0


def save_ckpt(path, unet, ema, opt, step, cycle, offset, args, save_time):
    state = {
        "step": step, "cycle": cycle, "offset": offset,
        "model": unet.state_dict(),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        "sched": {"num_train_timesteps": T_TRAIN, "beta_schedule": BETA_SCHED,
                  "prediction_type": "epsilon"},
        "rng": {
            "torch": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
        "config": dict(vars(args)),
        "saved_at": save_time,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic
    print(f"checkpoint saved at step {step} -> {path}", flush=True)


def train_step(unet, opt, ddpm, ema, sar, rgb, step, device):
    """One DDPM iteration: epsilon MSE on the (noisy RGB ++ SAR) condition."""
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    b = len(rgb)
    t = torch.randint(0, T_TRAIN, (b,), device=device)
    noise = torch.randn_like(rgb)
    noisy = ddpm.add_noise(rgb, noise, t)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        eps = unet(torch.cat([noisy, sar], dim=1), t).sample
    loss = F.mse_loss(eps.float(), noise)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(unet.parameters(), CLIP_GRAD)
    opt.step()
    ema.step(unet.parameters())
    return float(loss.item())


def load_train(args, data, stats):
    rows = valid_idx(data, "train")
    if args.limit_train:
        rows = rows[:args.limit_train]
    print(f"loading train: {len(rows):,} valid patches ...", flush=True)
    sar_np, rgb_np, _ = load_split(data, "train", rows, stats)
    return torch.from_numpy(sar_np), torch.from_numpy(rgb_np)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is required.")
    if not args.sample and not args.benchmark and args.steps <= 0:
        sys.exit("--steps N is required for training (N from prereg/addendum_diffusion.md).")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    seed_everything(args.seed)

    data = DATA_DIR
    stats = json.loads((data / "norm_stats.json").read_text())
    channels = CHANNELS_MAIN if args.unet == "main" else CHANNELS_FALLBACK
    ckpt_path = CKPT_DIR / "last.pt"

    if args.sample:
        run_sample(args, data, stats, channels, device)
        return

    sar, rgb = load_train(args, data, stats)
    n_train = len(sar)

    unet = build_unet(channels).to(device)
    ddpm = make_ddpm()
    print(f"UNet2DModel channels {channels} | "
          f"{sum(p.numel() for p in unet.parameters()) / 1e6:.1f}M params | "
          f"device {torch.cuda.get_device_name(0)}", flush=True)

    if args.benchmark:
        run_benchmark(args, unet, ddpm, sar, rgb, data, stats, device)
        return

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    wandb.init(project="sarosetta", name="diffusion", mode="offline",
               dir=str(CKPT_DIR), config={**vars(args), "channels": channels})

    opt = torch.optim.AdamW(unet.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ema = EMAModel(unet.parameters(), decay=EMA_DECAY)

    # fixed grid patches: 8 valid val patches, RandomState(0), logging only
    grows = np.sort(np.random.RandomState(0).choice(
        valid_idx(data, "validation"), size=GRID_N, replace=False))
    g_sar_np, g_rgb_np, g_raw = load_split(data, "validation", grows, stats, keep_raw=True)
    g_sar = torch.from_numpy(g_sar_np).to(device)

    unet_eval = build_unet(channels).to(device).eval()
    ddim = make_ddim()

    step, cycle, offset = 0, 0, 0
    last_save = time.time()
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        unet.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        ema.to(device)  # load_state_dict leaves shadow tensors on CPU
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"]["torch"])
        torch.cuda.set_rng_state_all(ck["rng"]["torch_cuda"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        step, cycle, offset = ck["step"], ck["cycle"], ck["offset"]
        last_save = ck.get("saved_at", time.time())
        print(f"resumed from {ckpt_path}: step {step}, cycle {cycle}, offset {offset}", flush=True)

    nb = (n_train + args.batch - 1) // args.batch
    t_start = time.time()
    unet.train()
    while step < args.steps:
        perm = np.random.RandomState(args.seed * 100_000 + cycle).permutation(n_train)
        for off in range(offset, nb):
            idx = perm[off * args.batch:(off + 1) * args.batch]
            sar_b = sar[idx].to(device, non_blocking=True)
            rgb_b = rgb[idx].to(device, non_blocking=True)
            loss = train_step(unet, opt, ddpm, ema, sar_b, rgb_b, step, device)
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}: {loss}")
            step += 1
            offset = off + 1
            if step % LOSS_EVERY == 0:
                wandb.log({"train/loss": loss, "train/lr": lr_at(step)}, step=step)
                print(f"step {step:7d}/{args.steps}  loss {loss:.4f}", flush=True)
            if (args.save_every_steps and step % args.save_every_steps == 0) \
                    or step >= args.steps \
                    or time.time() - last_save >= SAVE_EVERY_SEC:
                save_ckpt(ckpt_path, unet, ema, opt, step, cycle, offset, args, time.time())
                if not args.no_gcs:
                    gcs_upload(ckpt_path)
                last_save = time.time()
            if step % args.log_every == 0:
                log_grid(unet, ema, unet_eval, ddim, g_sar, g_rgb_np, g_raw,
                         stats, step, device)
                unet.train()
            if step >= args.steps:
                break  # stop exactly at N; the checkpoint above was the final one
        if step >= args.steps:
            break
        cycle += 1
        offset = 0

    # final EMA weights
    ema.copy_to(unet_eval.parameters())
    torch.save(unet_eval.state_dict(), CKPT_DIR / "ema_final.pt")
    print(f"wrote {CKPT_DIR / 'ema_final.pt'}; total time this session: "
          f"{(time.time() - t_start) / 3600:.2f} h", flush=True)
    wandb.finish()


def log_grid(unet, ema, unet_eval, ddim, g_sar, g_rgb_np, g_raw, stats, step, device):
    """8 fixed val patches: SAR | 2 EMA samples (25 DDIM steps) | target."""
    ema.copy_to(unet_eval.parameters())
    with torch.no_grad():
        samples = ddim_sample(unet_eval, g_sar, ddim, steps=25, n_samples=2, device=device)
    s = to01(samples.cpu().numpy())[..., PAD:-PAD, PAD:-PAD].transpose(0, 1, 3, 4, 2)  # (2,N,H,W,3)
    tgt = to01(g_rgb_np)[..., PAD:-PAD, PAD:-PAD].transpose(0, 2, 3, 1)  # (N,60,60,3)
    fig = render_grid(g_raw, s, tgt)
    wandb.log({"val/grid": wandb.Image(fig)}, step=step)
    plt.close(fig)
    print(f"step {step}: logged sample grid", flush=True)


def run_sample(args, data, stats, channels, device):
    """DDIM sampling with the EMA weights (addendum "Sampling")."""
    rows = sample_rows(data, args.sample_split, args.sample_limit)
    out_dir = Path(args.sample_out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    split = args.sample_split
    print(f"sampling {len(rows):,} valid {split} patches "
          f"(4 samples, {DDIM_STEPS} DDIM steps, eta 0) ...", flush=True)

    sar_np, _, _ = load_split(data, split, rows, stats)
    sar = torch.from_numpy(sar_np)

    unet = build_unet(channels).to(device).eval()
    ema_path = CKPT_DIR / "ema_final.pt"
    if ema_path.exists():
        unet.load_state_dict(torch.load(ema_path, map_location="cpu"))
        print(f"EMA weights from {ema_path}", flush=True)
    elif (CKPT_DIR / "last.pt").exists():
        ck = torch.load(CKPT_DIR / "last.pt", map_location="cpu", weights_only=False)
        ema = EMAModel(unet.parameters(), decay=EMA_DECAY)
        ema.load_state_dict(ck["ema"])
        ema.to(device)  # load_state_dict leaves shadow tensors on CPU
        ema.copy_to(unet.parameters())
        print(f"EMA weights from {CKPT_DIR / 'last.pt'} (step {ck['step']})", flush=True)
    else:
        sys.exit("no EMA weights: need ema_final.pt or last.pt")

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
            print(f"  {done:6d}/{n}  {rate:.1f} patches/s", flush=True)
    dt = time.time() - t0

    mean = np.clip(samples.astype(np.float32).mean(axis=1), 0.0, 1.0).astype(np.float16)
    std = samples.astype(np.float32).std(axis=1, ddof=0).astype(np.float16)
    np.save(out_dir / f"diffusion_{split}_idx.npy", rows.astype(np.int64))
    np.save(out_dir / f"diffusion_{split}_samples.npy", samples)
    np.save(out_dir / f"diffusion_{split}_mean.npy", mean)
    np.save(out_dir / f"diffusion_{split}_std.npy", std)
    print(f"{split}: {n} patches in {dt / 60:.1f} min ({n / dt:.1f} patches/s); "
          f"mean range [{mean.min():.3f}, {mean.max():.3f}]; "
          f"std range [{std.min():.3f}, {std.max():.3f}]", flush=True)
    print(f"wrote {out_dir / f'diffusion_{split}_{{idx,samples,mean,std}}.npy'}", flush=True)


def run_benchmark(args, unet, ddpm, sar, rgb, data, stats, device):
    """Timing only: train steps at batch 64, then a sampling timing."""
    opt = torch.optim.AdamW(unet.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ema = EMAModel(unet.parameters(), decay=EMA_DECAY)
    unet.train()
    perm = torch.randperm(len(sar))
    for w in range(args.bench_warmup):
        i = (w * args.batch) % (len(sar) - args.batch + 1)
        train_step(unet, opt, ddpm, ema, sar[perm[i:i + args.batch]].to(device),
                   rgb[perm[i:i + args.batch]].to(device), w, device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(args.bench_steps):
        i = (s * args.batch) % (len(sar) - args.batch + 1)
        train_step(unet, opt, ddpm, ema, sar[perm[i:i + args.batch]].to(device),
                   rgb[perm[i:i + args.batch]].to(device), s, device)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    rate = args.bench_steps / dt
    print(f"[BENCH] {args.bench_steps} steps at batch {args.batch} in {dt:.1f}s "
          f"= {rate:.2f} it/s (after {args.bench_warmup} warmup steps)", flush=True)
    print(f"[BENCH] cuda max memory: reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB, "
          f"allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)

    n_rule = math.floor(rate * args.bench_itps_budget / 10_000) * 10_000
    n_rule = min(n_rule, 200_000)
    fb = "  -> BELOW 2.5 it/s: use the fallback UNet (96, 192, 192, 384)!" if rate < 2.5 else ""
    print(f"[BENCH] N rule: floor({rate:.2f} it/s x {args.bench_itps_budget:.0f}s / 10,000) "
          f"capped at 200,000 -> N = {n_rule:,}{fb}", flush=True)
    print(f"[BENCH] projected training time for N: {n_rule / rate / 3600:.2f} h", flush=True)

    # sampling timing: --bench-sample-patch valid test patches, full protocol
    unet.eval()
    ddim = make_ddim()
    rows = valid_idx(data, "test")[:args.bench_sample_patch]
    sar_np, _, _ = load_split(data, "test", rows, stats)
    sar_b = torch.from_numpy(sar_np[:SAMPLE_BATCH])
    n_t = len(rows)
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, n_t, SAMPLE_BATCH):
            ddim_sample(unet, sar_b[:min(SAMPLE_BATCH, n_t - s)].to(device), ddim,
                        steps=DDIM_STEPS, n_samples=N_SAMPLES, device=device)
    dt = time.perf_counter() - t0
    per_patch = dt / n_t
    n_test = len(valid_idx(data, "test"))
    proj = per_patch * n_test
    print(f"[BENCH] sampling: {n_t} patches x {N_SAMPLES} samples x {DDIM_STEPS} DDIM steps "
          f"in {dt:.1f}s = {per_patch * 1000:.0f} ms/patch", flush=True)
    print(f"[BENCH] projected sampling of all {n_test:,} valid test patches: "
          f"{proj / 3600:.2f} h (addendum rule: full test if < 2 h, else 6,000 subset)", flush=True)


if __name__ == "__main__":
    main()
