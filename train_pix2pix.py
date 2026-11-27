#!/usr/bin/env python3
"""pix2pix: SAR (VV, VH) -> RGB (B04, B03, B02) translation, per PREREG.md.

Fixed by the pre-registration (PREREG.md "Models" + "Deviations"):
  U-Net generator with 6 downsampling blocks, ngf 64, BatchNorm, tanh output,
  dropout 0.5 in the 3 innermost decoder blocks; PatchGAN discriminator with
  2 strided layers, ndf 64, on the 5-channel concat of SAR and RGB; vanilla
  (BCE) GAN loss + 100*L1; Adam 2e-4, betas (0.5, 0.999), batch 16, 60 epochs
  (30 constant LR, then the original pix2pix linear decay over 30, final LR =
  base/31), N(0, 0.02) init, no augmentation, last checkpoint only (no
  checkpoint selection).

Data: valid patches only (the `valid` flag in meta.parquet). Each band is
clipped to the train p1/p99 in norm_stats.json, scaled to [-1, 1] and
reflect-padded 2 px to 64x64; everything is held in RAM. Outputs are cropped
back to 60x60 for the logged validation L1 (PREREG: "outputs are cropped back
to 60x60 for all metrics"); the training loss itself runs at 64x64.

Checkpoints: at the end of every epoch, G, D, both optimisers, both
schedulers, the epoch number and the torch/numpy/python RNG states are
written to ~/ckpt/pix2pix/seed{S}/last.pt (atomically). If that file exists,
training resumes automatically from it. When training completes,
G_final.pt is written.

Logging: W&B project "sarosetta", run "pix2pix-s{S}". Losses every 100
steps. Every 5 epochs: the L1 on a fixed set of 512 valid val patches (drawn
once with RandomState(0), independent of the run seed, so all runs log the
same patches) and an image grid of 8 of those patches (SAR | prediction |
target). Logging only -- never used to choose anything.

W&B auth: WANDB_MODE is honoured if set; otherwise the run goes online when
WANDB_API_KEY or a wandb.ai entry in ~/.netrc exists, and offline with a loud
warning otherwise (upload later with `wandb sync`).

Smoke/benchmark helpers (not part of the training protocol):
  --limit-train 512 --epochs 1 --val-every 1   one-epoch smoke test
  --benchmark                                  time --bench-steps steps
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import wandb

# --- protocol constants (PREREG.md) -----------------------------------------
BATCH = 16
EPOCHS = 60            # default; --epochs can override for smoke tests
LR = 2e-4
BETAS = (0.5, 0.999)
L1_WEIGHT = 100
NGF = NDF = 64
DROPOUT = 0.5
DISC_LAYERS = 2        # PatchGAN with 2 strided layers (34 px receptive field)
HOLD_EPOCHS = 30       # constant LR for 30 epochs ...
DECAY_EPOCHS = 30     # ... then linear decay to 0 over 30
PAD = 2                # reflect-pad 60x60 -> 64x64
SCHED_EPOCHS = HOLD_EPOCHS + DECAY_EPOCHS  # schedule always on the 60-epoch horizon
INPUT_NC, OUTPUT_NC = 2, 3  # s1_20m (VV, VH) -> s2_rgb (B04, B03, B02)
GRID_N = 8


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True, help="seeds torch, numpy and python")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--limit-train", type=int, default=0,
                   help="use only the first N valid train patches (smoke tests)")
    p.add_argument("--val-every", type=int, default=5,
                   help="log val L1 + image grid every N epochs (default 5)")
    p.add_argument("--val-size", type=int, default=512)
    p.add_argument("--benchmark", action="store_true",
                   help="timing benchmark only: no checkpoints, no W&B, no G_final")
    p.add_argument("--bench-steps", type=int, default=200)
    p.add_argument("--bench-warmup", type=int, default=10)
    p.add_argument("--data", default="~/data/sarosetta_20m")
    p.add_argument("--ckpt-root", default="~/ckpt/pix2pix")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --- data --------------------------------------------------------------------

def load_stats(data):
    stats = json.loads((data / "norm_stats.json").read_text())
    return stats


def valid_idx(data, split):
    meta = pd.read_parquet(data / "meta.parquet")
    m = meta[(meta["split"] == split) & meta["valid"]]
    return m["idx"].to_numpy()  # ascending; row order in each split's .npy


def scale_bands(x, p1, p99):
    """clip to [p1, p99] then scale to [-1, 1] (in place where possible)."""
    return (np.clip(x, p1, p99) - p1) * (2.0 / (p99 - p1)) - 1.0


def load_split(data, split, rows, stats, keep_raw=False, chunk=2048):
    """Preprocess the given row indices: clip/scale to [-1,1], reflect-pad to 64x64.
    Returns float32 arrays held in RAM: input (N,2,64,64), target (N,3,64,64)
    and, if keep_raw, the unclipped s1 dB (N,2,60,60) for grid display."""
    s1 = np.load(data / split / "s1_20m.npy", mmap_mode="r")
    s2 = np.load(data / split / "s2_rgb.npy", mmap_mode="r")
    n = len(rows)
    inp = np.empty((n, 2, 64, 64), np.float32)
    tgt = np.empty((n, 3, 64, 64), np.float32)
    raw = np.empty((n, 2, 60, 60), np.float32) if keep_raw else None
    pads = ((0, 0), (0, 0), (PAD, PAD), (PAD, PAD))
    for s in range(0, n, chunk):
        b = np.asarray(s1[rows[s:s + chunk]], dtype=np.float32)
        t = np.asarray(s2[rows[s:s + chunk]], dtype=np.float32)
        if keep_raw:
            raw[s:s + chunk] = b
        for i, band in enumerate(("VV", "VH")):
            st = stats["s1_20m"][band]
            b[:, i] = scale_bands(b[:, i], st["p1"], st["p99"])
        for i, band in enumerate(("B04", "B03", "B02")):
            st = stats["s2_rgb"][band]
            t[:, i] = scale_bands(t[:, i], st["p1"], st["p99"])
        inp[s:s + chunk] = np.pad(b, pads, mode="reflect")
        tgt[s:s + chunk] = np.pad(t, pads, mode="reflect")
    return inp, tgt, raw


# --- model (structure of the original pix2pix, 6 downsampling blocks) --------

class UnetSkipConnectionBlock(nn.Module):
    """As in the original pix2pix/CycleGAN UnetSkipConnectionBlock, with
    BatchNorm everywhere (so convs carry no bias, except the outermost upconv
    which has no norm)."""

    def __init__(self, outer_nc, inner_nc, input_nc=None, submodule=None,
                 outermost=False, innermost=False, use_dropout=False):
        super().__init__()
        self.outermost = outermost
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=False)
        downrelu = nn.LeakyReLU(0.2, inplace=True)
        downnorm = nn.BatchNorm2d(inner_nc)
        uprelu = nn.ReLU(inplace=True)
        upnorm = nn.BatchNorm2d(outer_nc)
        if outermost:  # tanh output, no norm, bias on the output conv
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            down, up = [downconv], [uprelu, upconv, nn.Tanh()]
        elif innermost:  # no norm on the innermost down path
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=False)
            down, up = [downrelu, downconv], [uprelu, upconv, upnorm]
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=False)
            down, up = [downrelu, downconv, downnorm], [uprelu, upconv, upnorm]
        if use_dropout:  # 0.5, in the 3 innermost decoder blocks
            up = up + [nn.Dropout(DROPOUT)]
        model = down + ([submodule] if submodule is not None else []) + up
        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        return torch.cat([x, self.model(x)], 1)


class UnetGenerator(nn.Module):
    """U-Net, 6 downsampling blocks for 64x64 (bottleneck at 1x1), ngf 64.
    Dropout 0.5 in the 3 innermost decoder blocks (blocks B1-B3 below)."""

    def __init__(self, input_nc=INPUT_NC, output_nc=OUTPUT_NC, ngf=NGF):
        super().__init__()
        b = UnetSkipConnectionBlock(ngf * 8, ngf * 8, innermost=True, use_dropout=True)        # B1 (innermost)
        b = UnetSkipConnectionBlock(ngf * 8, ngf * 8, submodule=b, use_dropout=True)           # B2
        b = UnetSkipConnectionBlock(ngf * 4, ngf * 8, submodule=b, use_dropout=True)          # B3
        b = UnetSkipConnectionBlock(ngf * 2, ngf * 4, submodule=b)                            # B4
        b = UnetSkipConnectionBlock(ngf, ngf * 2, submodule=b)                                # B5
        b = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=b, outermost=True)  # B6
        self.model = b

    def forward(self, x):
        return self.model(x)


class NLayerDiscriminator(nn.Module):
    """PatchGAN, n_layers=2 (34 px receptive field), ndf 64, sigmoid output
    (vanilla BCE GAN loss)."""

    def __init__(self, input_nc=INPUT_NC + OUTPUT_NC, ndf=NDF, n_layers=DISC_LAYERS):
        super().__init__()
        seq = [nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)]
        nf = ndf
        for _ in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            seq += [nn.Conv2d(nf_prev, nf, kernel_size=4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(nf), nn.LeakyReLU(0.2, inplace=True)]
        seq += [nn.Conv2d(nf, 1, kernel_size=4, stride=1, padding=1), nn.Sigmoid()]
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)


def init_weights(m):
    """N(0, 0.02) for conv/linear weights (zero bias), N(1, 0.02)/0 for BatchNorm."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.constant_(m.bias, 0.0)


def lr_lambda(epoch):
    """epoch = 0-based index of the epoch about to run. The original pix2pix
    rule (niter=30, niter_decay=30): constant for 30 epochs, then
    1 - max(0, epoch + 1 - 30) / 31, so the last epoch runs at base/31."""
    return 1.0 - max(0, epoch + 1 - HOLD_EPOCHS) / float(DECAY_EPOCHS + 1)


def gan_bce(pred, target_is_real):
    """Vanilla BCE GAN loss on sigmoid outputs."""
    t = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    return F.binary_cross_entropy(pred, t)


# --- validation logging (logging only, never used for selection) -------------

def to01(x):
    return np.clip((x + 1.0) / 2.0, 0.0, 1.0)


def render_grid(sar_raw, pred, target, stats):
    """8 rows: SAR (VV, VH, VV-VH false colour) | prediction | target, 60x60."""
    vv_vh = stats["s1_20m_vv_minus_vh"]["VV-VH"]
    fig, axes = plt.subplots(GRID_N, 3, figsize=(4.8, 1.55 * GRID_N + 0.4))
    for r in range(GRID_N):
        vv, vh = sar_raw[r, 0], sar_raw[r, 1]
        fc = np.stack([
            np.clip((vv - stats["s1_20m"]["VV"]["p1"]) / (stats["s1_20m"]["VV"]["p99"] - stats["s1_20m"]["VV"]["p1"]), 0, 1),
            np.clip((vh - stats["s1_20m"]["VH"]["p1"]) / (stats["s1_20m"]["VH"]["p99"] - stats["s1_20m"]["VH"]["p1"]), 0, 1),
            np.clip((vv - vh - vv_vh["p1"]) / (vv_vh["p99"] - vv_vh["p1"]), 0, 1),
        ], axis=-1)
        p = to01(pred[r].transpose(1, 2, 0))[PAD:-PAD, PAD:-PAD]
        t = to01(target[r].transpose(1, 2, 0))[PAD:-PAD, PAD:-PAD]
        for c, img in enumerate((fc, p, t)):
            axes[r, c].imshow(img)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    axes[0, 0].set_title("SAR (VV, VH, VV-VH)", fontsize=9)
    axes[0, 1].set_title("prediction", fontsize=9)
    axes[0, 2].set_title("target", fontsize=9)
    fig.tight_layout()
    return fig


# --- training loop -------------------------------------------------------------

def train_step(G, D, opt_G, opt_D, sar, rgb):
    """One pix2pix iteration: D update then G update (original pix2pix)."""
    opt_G.zero_grad(set_to_none=True)
    opt_D.zero_grad(set_to_none=True)
    fake = G(sar)                                        # (B, 3, 64, 64), tanh
    # D: real pair -> 1, fake pair (detached) -> 0
    pred_real = D(torch.cat([sar, rgb], 1))
    pred_fake = D(torch.cat([sar, fake.detach()], 1))
    loss_d = 0.5 * (gan_bce(pred_real, True) + gan_bce(pred_fake, False))
    loss_d.backward()
    opt_D.step()
    # G: fool D on the fake pair + 100*L1
    pred_fake = D(torch.cat([sar, fake], 1))
    l1 = F.l1_loss(fake, rgb)
    loss_g = gan_bce(pred_fake, True) + L1_WEIGHT * l1
    loss_g.backward()
    opt_G.step()
    return loss_d.item(), loss_g.item(), l1.item()


def save_ckpt(path, epoch, G, D, opt_G, opt_D, sched_G, sched_D, args):
    state = {
        "epoch": epoch,  # number of completed epochs; next epoch index
        "G": G.state_dict(), "D": D.state_dict(),
        "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(),
        "sched_G": sched_G.state_dict(), "sched_D": sched_D.state_dict(),
        "rng": {
            "torch": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
        "config": dict(vars(args)),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic


def wandb_mode():
    if os.environ.get("WANDB_MODE"):
        return os.environ["WANDB_MODE"]
    if os.environ.get("WANDB_API_KEY"):
        return "online"
    netrc = Path.home() / ".netrc"
    if netrc.exists() and "wandb.ai" in netrc.read_text():
        return "online"
    print("WARNING: no W&B credentials (WANDB_API_KEY / ~/.netrc) -- logging OFFLINE. "
          "Set WANDB_API_KEY or run `wandb login` for online runs; upload offline "
          "runs later with `wandb sync`.", flush=True)
    return "offline"


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is required.")
    dev = torch.device("cuda")
    torch.set_num_threads(4)
    seed_everything(args.seed)

    data = Path(args.data).expanduser()
    stats = load_stats(data)
    out_dir = Path(args.ckpt_root).expanduser() / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data in RAM ----
    rows = valid_idx(data, "train")
    if args.limit_train:
        rows = rows[:args.limit_train]
    print(f"loading train: {len(rows):,} valid patches ...", flush=True)
    t0 = time.time()
    train_sar_np, train_rgb_np, _ = load_split(data, "train", rows, stats)
    train_sar = torch.from_numpy(train_sar_np)
    train_rgb = torch.from_numpy(train_rgb_np)
    n_train = len(train_sar)
    n_batches = (n_train + BATCH - 1) // BATCH
    assert train_sar.shape == (n_train, 2, 64, 64) and train_rgb.shape == (n_train, 3, 64, 64)

    if not args.benchmark:
        # fixed val set: drawn once with RandomState(0), independent of the run
        # seed, so every run logs the same patches (logging only)
        vrows = valid_idx(data, "validation")
        sel = np.random.RandomState(0).choice(vrows, size=args.val_size, replace=False)
        print(f"loading val: {args.val_size} fixed valid patches "
              f"(RandomState(0), first {GRID_N} also make the grid) ...", flush=True)
        val_sar_np, val_rgb_np, val_raw = load_split(data, "validation", sel, stats, keep_raw=True)
        val_sar = torch.from_numpy(val_sar_np)
        val_rgb = torch.from_numpy(val_rgb_np)

    # ---- models ----
    G = UnetGenerator().to(dev)
    D = NLayerDiscriminator().to(dev)
    G.apply(init_weights)
    D.apply(init_weights)
    opt_G = torch.optim.Adam(G.parameters(), lr=LR, betas=BETAS)
    opt_D = torch.optim.Adam(D.parameters(), lr=LR, betas=BETAS)
    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, lr_lambda)
    sched_D = torch.optim.lr_scheduler.LambdaLR(opt_D, lr_lambda)

    print(f"seed {args.seed} | device {torch.cuda.get_device_name(0)} | "
          f"G params {sum(p.numel() for p in G.parameters()):,} | "
          f"D params {sum(p.numel() for p in D.parameters()):,}", flush=True)

    # first-batch shape check
    with torch.no_grad():
        g0 = G(train_sar[:BATCH].to(dev))
        d0 = D(torch.cat([train_sar[:BATCH].to(dev), g0], 1))
    assert g0.shape == (BATCH, 3, 64, 64), g0.shape
    assert d0.shape == (BATCH, 1, 15, 15), d0.shape  # 4x4 s1 p1 conv on 16x16

    # ---- benchmark mode: time N steps, then exit (no ckpt, no W&B) ----
    if args.benchmark:
        perm = torch.randperm(n_train)
        for _ in range(args.bench_warmup):
            i = (_ * BATCH) % n_train
            train_step(G, D, opt_G, opt_D,
                       train_sar[perm[i:i + BATCH]].to(dev), train_rgb[perm[i:i + BATCH]].to(dev))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for s in range(args.bench_steps):
            i = (s * BATCH) % (n_train - BATCH + 1)
            train_step(G, D, opt_G, opt_D,
                       train_sar[perm[i:i + BATCH]].to(dev), train_rgb[perm[i:i + BATCH]].to(dev))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rate = args.bench_steps / dt
        print(f"[BENCH] seed {args.seed}: {args.bench_steps} steps in {dt:.1f}s = {rate:.2f} it/s "
              f"(with {args.bench_warmup} warmup steps before timing)", flush=True)
        print(f"[BENCH] cuda max memory: reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB, "
              f"allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        est = n_batches * EPOCHS / rate / 3600
        print(f"[BENCH] full run estimate: {n_batches} steps/epoch x {EPOCHS} epochs = "
              f"{n_batches * EPOCHS:,} steps -> {est:.2f} h at this rate", flush=True)
        return

    # ---- W&B ----
    mode = wandb_mode()
    run = wandb.init(project="sarosetta", name=f"pix2pix-s{args.seed}",
                     mode=mode, resume="allow", config=dict(vars(args)))

    # ---- resume ----
    ckpt_path = out_dir / "last.pt"
    start_epoch = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        opt_G.load_state_dict(ck["opt_G"])
        opt_D.load_state_dict(ck["opt_D"])
        sched_G.load_state_dict(ck["sched_G"])
        sched_D.load_state_dict(ck["sched_D"])
        torch.set_rng_state(ck["rng"]["torch"])
        torch.cuda.set_rng_state_all(ck["rng"]["torch_cuda"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        start_epoch = ck["epoch"]
        print(f"resumed from {ckpt_path}: {start_epoch} epochs done, "
              f"continuing at epoch {start_epoch}/{args.epochs}", flush=True)

    # ---- epochs ----
    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        G.train()
        D.train()
        perm = torch.randperm(n_train)  # global torch RNG; state saved in ckpt
        te = time.time()
        for bi in range(n_batches):
            idx = perm[bi * BATCH:(bi + 1) * BATCH]
            sar = train_sar[idx].to(dev, non_blocking=True)
            rgb = train_rgb[idx].to(dev, non_blocking=True)
            loss_d, loss_g, l1 = train_step(G, D, opt_G, opt_D, sar, rgb)
            step = epoch * n_batches + bi
            if not (np.isfinite(loss_d) and np.isfinite(loss_g) and np.isfinite(l1)):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}: "
                                   f"D={loss_d} G={loss_g} L1={l1}")
            if step % 100 == 0:
                wandb.log({"D_loss": loss_d, "G_loss": loss_g, "G_l1": l1,
                           "lr_G": sched_G.get_last_lr()[0], "lr_D": sched_D.get_last_lr()[0]},
                          step=step)
                print(f"epoch {epoch} step {step:6d}/{n_batches * args.epochs} "
                      f"D {loss_d:.3f} G {loss_g:.3f} (L1 {l1:.4f})", flush=True)
        sched_G.step()
        sched_D.step()
        save_ckpt(ckpt_path, epoch + 1, G, D, opt_G, opt_D, sched_G, sched_D, args)
        print(f"epoch {epoch} done in {(time.time() - te) / 60:.1f} min; "
              f"checkpoint saved (epoch {epoch + 1}/{args.epochs})", flush=True)

        # every val_every epochs: L1 on the fixed val set + image grid (logging only)
        if (epoch + 1) % args.val_every == 0:
            G.eval()
            maes = []
            with torch.no_grad():
                for s in range(0, args.val_size, 256):
                    fake = G(val_sar[s:s + 256].to(dev))[..., PAD:-PAD, PAD:-PAD]
                    real = val_rgb[s:s + 256].to(dev)[..., PAD:-PAD, PAD:-PAD]
                    maes.append((fake - real).abs().mean(dim=(1, 2, 3)).cpu())
                # [0,1]-scale L1 on the cropped 60x60, mean over the fixed val set
                val_l1 = torch.cat(maes).mean().item() / 2.0
                grid_pred = G(val_sar[:GRID_N].to(dev)).cpu().numpy()
            fig = render_grid(val_raw[:GRID_N], grid_pred, val_rgb_np[:GRID_N], stats)
            G.train()
            wandb.log({"val/L1_0_1": val_l1, "val/grid": wandb.Image(fig)},
                      step=(epoch + 1) * n_batches - 1)
            plt.close(fig)
            print(f"epoch {epoch}: val L1 (60x60, [0,1] scale) = {val_l1:.4f}", flush=True)

    # ---- done ----
    if start_epoch >= args.epochs:
        print(f"checkpoint already at epoch {start_epoch} >= {args.epochs}; nothing to train", flush=True)
    torch.save(G.state_dict(), out_dir / "G_final.pt")
    print(f"wrote {out_dir / 'G_final.pt'}; total time this session: "
          f"{(time.time() - t_start) / 3600:.2f} h", flush=True)
    run.finish()


if __name__ == "__main__":
    main()
