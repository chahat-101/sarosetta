#!/usr/bin/env python3
"""Read-only diagnostics for the diffusion checkpoint: is the SAR being used?

Two swap tests, both with the raw and the EMA weights from --ckpt, on fixed
valid validation patches (RandomState(--seed-patches)):

1. Sample-space swap test (--swap-n patches, default 256): 2 DDIM samples per
   patch, 50 steps, eta 0, seeds 1000+k, once with each patch's true SAR and
   once with the SAR shuffled across patches (fixed RandomState(--seed-shuffle)
   permutation; identical noise per position). Reports the mean L1 between the
   sample mean (clipped to [0,1]) and the target ([0,1], 60x60) for
   raw/EMA x true/shuffled SAR, and the degradation from shuffling.
   Also saves a grid (--grid-out, default /tmp/diag_grid.png) of the same 8
   patches as the training grid: SAR | raw s0 | raw s1 | EMA s0 | target.

2. Epsilon-prediction swap test (--eps-n patches, default 512): for
   t in {50, 250, 500, 750, 950}, add noise with a per-t fixed seed
   (--seed-noise + t) and predict epsilon twice -- true SAR vs shuffled SAR
   on the SAME noisy input. Reports MSE(true), MSE(shuffled) and the relative
   gap per t. A condition-using model shows a gap that peaks at mid-high t;
   ~0 everywhere means the condition is ignored.

Interpretation guide (measured at step 11,379/70,000): the epsilon gap was
already large (up to ~28% at t=750) while the sampled-mean L1 gap was tiny
(~0.7%), i.e. the conditioning is active but weak; re-run this later in
training to track both.

Safe on a live run: reads the checkpoint once (copy ~/ckpt/diffusion/last.pt
to /tmp first, or pass it directly -- saves are atomic), and keeps batches
small to share the GPU. No writes outside --grid-out.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.training_utils import EMAModel

from train_diffusion import (CHANNELS_FALLBACK, CHANNELS_MAIN, PAD, build_unet,
                             ddim_sample, make_ddim, make_ddpm, to01)
from train_pix2pix import load_split, valid_idx

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path("~/data/sarosetta_20m").expanduser()
TS = (50, 250, 500, 750, 950)
GRID_N = 8


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/tmp/diag.pt",
                   help="checkpoint to inspect (copy of ~/ckpt/diffusion/last.pt)")
    p.add_argument("--unet", choices=("main", "fallback"), default="fallback",
                   help="must match the config the checkpoint was trained with")
    p.add_argument("--swap-n", type=int, default=256, help="patches for the sample-space swap test")
    p.add_argument("--eps-n", type=int, default=512, help="patches for the epsilon swap test")
    p.add_argument("--sample-batch", type=int, default=16, help="small, to share the GPU")
    p.add_argument("--batch", type=int, default=64, help="epsilon-test batch")
    p.add_argument("--grid-out", default="/tmp/diag_grid.png")
    p.add_argument("--json-out", default=None,
                   help="also write all numbers to this JSON path (exploratory record)")
    p.add_argument("--seed-patches", type=int, default=0)
    p.add_argument("--seed-shuffle", type=int, default=1)
    p.add_argument("--seed-noise", type=int, default=10_000)
    return p.parse_args()


def load_models(ckpt_path, channels, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"checkpoint: step {ck['step']}, cycle {ck['cycle']}, offset {ck['offset']}", flush=True)
    ck_info = {"step": int(ck["step"]), "cycle": int(ck["cycle"]),
               "offset": int(ck["offset"])}
    unet_raw = build_unet(channels).to(device).eval()
    unet_raw.load_state_dict(ck["model"])
    unet_ema = build_unet(channels).to(device).eval()
    ema = EMAModel(unet_ema.parameters(), decay=0.9999)
    ema.load_state_dict(ck["ema"])
    ema.to(device)  # load_state_dict leaves shadow tensors on CPU
    ema.copy_to(unet_ema.parameters())
    return unet_raw, unet_ema, ck_info


def fixed_rows(data, n, seed):
    return np.sort(np.random.RandomState(seed).choice(
        valid_idx(data, "validation"), size=n, replace=False))


def sample_all(unet, cond_np, batch, device):
    """2 DDIM samples per patch, 50 steps, eta 0, seeds 1000+k -> (N,2,3,60,60)."""
    ddim = make_ddim()
    out = np.empty((len(cond_np), 2, 3, 60, 60), np.float32)
    sar = torch.from_numpy(cond_np)
    for s in range(0, len(cond_np), batch):
        with torch.no_grad():
            x = ddim_sample(unet, sar[s:s + batch].to(device), ddim,
                            steps=50, n_samples=2, device=device)
        x = to01(x.cpu().numpy())[..., PAD:-PAD, PAD:-PAD]  # (2,b,3,60,60) in [0,1]
        out[s:s + x.shape[1]] = x.transpose(1, 0, 2, 3, 4)
    return out


def swap_test(args, data, stats, unet_raw, unet_ema, device):
    rows = fixed_rows(data, args.swap_n, args.seed_patches)
    sar_np, tgt_np, _ = load_split(data, "validation", rows, stats)
    tgt = to01(tgt_np)[..., PAD:-PAD, PAD:-PAD]  # (N,3,60,60) in [0,1]
    shuf = np.random.RandomState(args.seed_shuffle).permutation(args.swap_n)
    print(f"sample-space swap test: {args.swap_n} patches, 2 samples, 50 DDIM steps", flush=True)
    results = {}
    for name, unet in (("raw", unet_raw), ("ema", unet_ema)):
        for tag, cond in (("true", sar_np), ("shuffled", sar_np[shuf])):
            t0 = time.time()
            s = sample_all(unet, cond, args.sample_batch, device)
            mean = np.clip(s.mean(axis=1), 0.0, 1.0)
            l1 = float(np.abs(mean - tgt).mean())
            results[(name, tag)] = l1
            print(f"  {name:3s} {tag:8s} SAR: mean L1 to target = {l1:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print("\nsummary (mean L1, lower = closer to target):")
    for tag in ("true", "shuffled"):
        print(f"  {tag:8s}  raw {results[('raw', tag)]:.4f}   ema {results[('ema', tag)]:.4f}")
    print(f"  degradation from shuffling: "
          f"raw +{results[('raw', 'shuffled')] - results[('raw', 'true')]:.4f}, "
          f"ema +{results[('ema', 'shuffled')] - results[('ema', 'true')]:.4f}\n")
    return results


def eps_test(args, data, stats, unet_raw, unet_ema, device):
    rows = fixed_rows(data, args.eps_n, args.seed_patches)
    sar_np, rgb_np, _ = load_split(data, "validation", rows, stats)
    sar = torch.from_numpy(sar_np)
    rgb = torch.from_numpy(rgb_np)
    shuf = np.random.RandomState(args.seed_shuffle).permutation(args.eps_n)
    ddpm = make_ddpm()
    print(f"epsilon swap test: {args.eps_n} patches, t in {TS}", flush=True)

    def eps_mse(unet, cond, noisy, noise, t):
        tb = torch.full((len(noisy),), t, dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            eps = unet(torch.cat([noisy, cond], dim=1), tb).sample
        return F.mse_loss(eps.float(), noise).item()

    results = {}
    for name, unet in (("raw", unet_raw), ("ema", unet_ema)):
        for t in TS:
            g = torch.Generator(device=device).manual_seed(args.seed_noise + t)
            noise = torch.randn(args.eps_n, 3, 64, 64, device=device, generator=g)
            acc = {"true": 0.0, "shuffled": 0.0}
            for s in range(0, args.eps_n, args.batch):
                nb = len(sar[s:s + args.batch])
                tb = torch.full((nb,), t, dtype=torch.long, device=device)
                noisy = ddpm.add_noise(rgb[s:s + args.batch].to(device),
                                       noise[s:s + args.batch], tb)
                n = noise[s:s + args.batch]
                acc["true"] += eps_mse(unet, sar[s:s + args.batch].to(device), noisy, n, t) * nb
                acc["shuffled"] += eps_mse(unet, sar[shuf[s:s + args.batch]].to(device), noisy, n, t) * nb
            results[(name, t)] = (acc["true"] / args.eps_n, acc["shuffled"] / args.eps_n)
            mt, ms = results[(name, t)]
            print(f"  {name:3s} t={t:4d}  MSE(true) {mt:.4f}  MSE(shuffled) {ms:.4f}  "
                  f"gap {(ms - mt) / mt * 100:+.2f}%", flush=True)

    print("\ntable (relative gap = (MSE_shuf - MSE_true) / MSE_true):")
    print(f"{'t':>5} | {'raw MSE true':>12} {'raw MSE shuf':>12} {'raw gap':>8} | "
          f"{'ema MSE true':>12} {'ema MSE shuf':>12} {'ema gap':>8}")
    for t in TS:
        rt, rs = results[("raw", t)]
        et, es = results[("ema", t)]
        print(f"{t:>5} | {rt:>12.4f} {rs:>12.4f} {(rs - rt) / rt * 100:>7.2f}% | "
              f"{et:>12.4f} {es:>12.4f} {(es - et) / et * 100:>7.2f}%")
    return results


def save_grid(args, data, stats, unet_raw, unet_ema, device):
    """The same 8 patches as the training grid: SAR | raw s0 | raw s1 | EMA s0 | target."""
    grows = fixed_rows(data, GRID_N, args.seed_patches)
    g_sar_np, g_tgt_np, g_raw = load_split(data, "validation", grows, stats, keep_raw=True)
    ddim = make_ddim()
    with torch.no_grad():
        s_raw = ddim_sample(unet_raw, torch.from_numpy(g_sar_np).to(device), ddim,
                            steps=50, n_samples=2, device=device).cpu().numpy()
        s_ema = ddim_sample(unet_ema, torch.from_numpy(g_sar_np).to(device), ddim,
                            steps=50, n_samples=2, device=device).cpu().numpy()

    def to_img(x):  # (3,64,64) [-1,1] -> (60,60,3) [0,1]
        return to01(x)[..., PAD:-PAD, PAD:-PAD].transpose(1, 2, 0)

    fig, axes = plt.subplots(GRID_N, 5, figsize=(8, 1.55 * GRID_N + 0.4))
    for r in range(GRID_N):
        vv, vh = g_raw[r, 0], g_raw[r, 1]
        fc = np.stack([vv, vh, vv - vh], axis=-1)
        fc = np.clip((fc - fc.min()) / (fc.max() - fc.min() + 1e-8), 0, 1)
        imgs = [fc, to_img(s_raw[0, r]), to_img(s_raw[1, r]), to_img(s_ema[0, r]),
                to01(g_tgt_np[r])[..., PAD:-PAD, PAD:-PAD].transpose(1, 2, 0)]
        for c, img in enumerate(imgs):
            axes[r, c].imshow(img, vmin=0, vmax=1)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    for c, t in enumerate(["SAR (VV, VH, VV-VH)", "raw s0", "raw s1", "EMA s0", "target"]):
        axes[0, c].set_title(t, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.grid_out, dpi=110)
    plt.close(fig)
    print(f"\nwrote {args.grid_out}")


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    device = "cuda"
    channels = CHANNELS_MAIN if args.unet == "main" else CHANNELS_FALLBACK
    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())
    unet_raw, unet_ema, ck_info = load_models(args.ckpt, channels, device)
    swap_results = swap_test(args, DATA_DIR, stats, unet_raw, unet_ema, device)
    save_grid(args, DATA_DIR, stats, unet_raw, unet_ema, device)
    eps_results = eps_test(args, DATA_DIR, stats, unet_raw, unet_ema, device)

    if args.json_out:
        result = {
            "script": "diag_diffusion.py",
            "exploratory": True,
            "ckpt": str(Path(args.ckpt).expanduser()),
            "unet": args.unet,
            "checkpoint": ck_info,
            "seeds": {"patches": args.seed_patches, "shuffle": args.seed_shuffle,
                      "noise": args.seed_noise},
            "sample_space_swap": {
                "n_patches": args.swap_n, "n_samples_per_patch": 2,
                "ddim_steps": 50, "unit": "mean L1 between sample mean and target, [0,1]",
                "mean_l1": {f"{name}_{tag}": v for (name, tag), v in swap_results.items()},
                "degradation_from_shuffling": {
                    "raw": swap_results[("raw", "shuffled")] - swap_results[("raw", "true")],
                    "ema": swap_results[("ema", "shuffled")] - swap_results[("ema", "true")]},
            },
            "epsilon_swap": {
                "n_patches": args.eps_n, "unit": "MSE of predicted epsilon",
                "per_t": [{"t": t,
                           "raw_mse_true": eps_results[("raw", t)][0],
                           "raw_mse_shuffled": eps_results[("raw", t)][1],
                           "raw_gap": (eps_results[("raw", t)][1] - eps_results[("raw", t)][0])
                                      / eps_results[("raw", t)][0],
                           "ema_mse_true": eps_results[("ema", t)][0],
                           "ema_mse_shuffled": eps_results[("ema", t)][1],
                           "ema_gap": (eps_results[("ema", t)][1] - eps_results[("ema", t)][0])
                                      / eps_results[("ema", t)][0]}
                          for t in TS],
            },
            "grid": args.grid_out,
        }
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
