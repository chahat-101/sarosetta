#!/usr/bin/env python3
"""Evaluate the pix2pix translation ensemble: pixel metrics, H2 (does ensemble
disagreement flag wrong pixels?) and H1 (do pixel metrics track semantic
fidelity?), per PREREG.md. Test is opt-in: the default run is validation only.

Ensemble choice (recorded here and in the JSON): the 3 generators from
~/ckpt/pix2pix/seed{0,1,2}/G_final.pt are run in eval() mode, i.e. BatchNorm
uses running statistics and dropout is off, so each member is deterministic
given its seed. All ensemble uncertainty comes from the training seeds only.

Inference: all rows of the split, aligned with idx (arrays are row-ordered by
idx; load_split_meta asserts this). Inputs are preprocessed exactly as in
training (train_pix2pix.scale_bands to [-1, 1] with the train p1/p99 of
norm_stats.json, reflect-pad 2 px to 64x64); outputs are cropped back to 60x60
and mapped to [0, 1]. Targets are s2_rgb clipped to the train p1/p99 and
scaled to [0, 1] (clip_embed.clip_scale). Saved as float16 to
~/data/translations/{split}_members.npy (N, 3 seeds, 3, 60, 60), plus
{split}_mean.npy and {split}_std.npy (N, 3, 60, 60), std being the per-pixel
std across members (ddof=0), per channel.

All metrics use valid patches only (the `valid` flag in meta.parquet):
  - PSNR (MSE over the whole patch, 10*log10(1/mse), [0,1] scale)
  - SSIM (skimage, data_range=1, channel_axis=0 -> channel-averaged)
  - LPIPS (AlexNet, inputs scaled to [-1, 1])
computed for the ensemble mean and each member; means with 1,000-resample
bootstrap CIs over patches (seed 0).

H2 (prereg: evaluated on test; the validation run reports it as a preview):
per-pixel error = |mean - target| averaged over RGB; tau = 75th percentile of
that error over all validation valid pixels (computed in the validation run,
read back from results/translation_validation.json for the test run); a pixel
is wrong if error > tau; the score is the per-pixel ensemble std averaged over
RGB. AUROC on 2,000,000 pixels sampled from valid test pixels with seed 0;
CI by 1,000 bootstrap resamples over patches (patch multiplicities as sample
weights), seed 0. Calibration descriptives: Spearman(std, error), mean error
by std decile, reliability plot.

H1: the translated ensemble means are embedded with exactly the CLIP model and
preprocessing of clip_embed.py (OpenAI ViT-L-14-quickgelu via open_clip, fp16,
60 -> 224 bicubic; functions imported from clip_embed, not copied), saved to
~/data/clip_l14/{split}_translated.npy. Semantic fidelity = cosine(translated,
real optical) per patch (real optical embeddings computed with clip_embed's
own batch_gen/band_bounds and saved where clip_embed.py would put them, if not
already present). Secondary: per-patch sample-wise AP of CLIP zero-shot on
the translation. Spearman rho of PSNR/SSIM/LPIPS vs fidelity across patches,
each with a 1,000-resample bootstrap CI (seed 0).

Outputs: results/translation_{split}.json (every reported number),
results/translation_{split}_reliability.png,
results/translation_{split}_psnr_fidelity.png, and for test additionally
results/translation_test_grid.png (6 patches picked with seed 0, not
cherry-picked: SAR false colour | 3 members | mean | std | target | error |
wrong mask).

usage: python3 eval_translation.py [--splits validation] [--splits validation test]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

# train_pix2pix sets the Agg backend on import; import it before pyplot
from train_pix2pix import PAD, UnetGenerator, scale_bands

import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr
from skimage.metrics import structural_similarity
from sklearn.metrics import label_ranking_average_precision_score, roc_auc_score
import lpips

from clip_embed import (BATCH as CLIP_BATCH, Clip, DATA_DIR, OUT_DIR as CLIP_DIR,
                        S2_KEYS, band_bounds, batch_gen, clip_scale, load_split_meta,
                        sar_batch_gen)

REPO = Path(__file__).resolve().parent
RESULTS_DIR = REPO / "results"
TRANS_DIR = Path("~/data/translations").expanduser()
CKPT_ROOT = Path("~/ckpt/pix2pix").expanduser()

SEEDS = (0, 1, 2)
IM = 60                      # patches are 60x60; pix2pix runs at 64 (reflect-pad 2)
N_BOOT = 1000                # bootstrap resamples over patches for every CI
BOOT_SEED = 0                # seed for every bootstrap
H2_PIXELS = 2_000_000        # pixels sampled for AUROC (PREREG H2)
TAU_PCT = 75                 # tau is the 75th percentile of validation error
GRID_N = 6                    # example grid rows, picked with seed 0
ENSEMBLE_NOTE = ("generators in eval() mode: BatchNorm running stats, dropout "
                 "off; each member deterministic given its seed; ensemble "
                 "uncertainty comes from the training seeds only")


# ---------------------------------------------------------------- inference --

def run_members(split, stats, dev, log=print):
    """Translate every row of `split` with each seed's generator.
    Returns (N, 3, 3, 60, 60) float32 in [0, 1], row-aligned with idx."""
    s1 = np.load(DATA_DIR / split / "s1_20m.npy", mmap_mode="r")
    n = len(s1)
    inp = np.empty((n, 2, 64, 64), np.float32)
    pads = ((0, 0), (0, 0), (PAD, PAD), (PAD, PAD))
    for s in range(0, n, 2048):
        b = np.array(s1[s:s + 2048], dtype=np.float32)  # copy: mmap slices are read-only
        for i, band in enumerate(("VV", "VH")):
            st = stats["s1_20m"][band]
            b[:, i] = scale_bands(b[:, i], st["p1"], st["p99"])
        inp[s:s + 2048] = np.pad(b, pads, mode="reflect")   # as in training

    members = np.empty((n, len(SEEDS), 3, IM, IM), np.float32)
    x = torch.from_numpy(inp)
    for k, seed in enumerate(SEEDS):
        G = UnetGenerator().to(dev)
        G.load_state_dict(torch.load(CKPT_ROOT / f"seed{seed}" / "G_final.pt",
                                     map_location="cpu"))
        G.eval()  # BatchNorm running stats, dropout off -> deterministic
        with torch.no_grad():
            for s in range(0, n, 512):
                out = G(x[s:s + 512].to(dev))[..., PAD:-PAD, PAD:-PAD]
                out = ((out + 1.0) / 2.0).clamp(0.0, 1.0)
                members[s:s + len(out), k] = out.cpu().numpy()
        del G
        torch.cuda.empty_cache()
        log(f"    member seed {seed}: done")
    return members


def load_target(split, stats):
    """s2_rgb clipped to train p1/p99, scaled to [0, 1]; all rows, idx-aligned."""
    s2 = np.load(DATA_DIR / split / "s2_rgb.npy", mmap_mode="r")
    lo, hi = band_bounds(stats["s2_rgb"], S2_KEYS)
    n = len(s2)
    tgt = np.empty((n, 3, IM, IM), np.float32)
    for s in range(0, n, 2048):
        tgt[s:s + 2048] = clip_scale(np.array(s2[s:s + 2048], dtype=np.float32), lo, hi)
    return tgt


def save_translations(split, members, mean, std):
    TRANS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(TRANS_DIR / f"{split}_members.npy", members.astype(np.float16))
    np.save(TRANS_DIR / f"{split}_mean.npy", mean.astype(np.float16))
    np.save(TRANS_DIR / f"{split}_std.npy", std.astype(np.float16))
    return {k: str(TRANS_DIR / f"{split}_{k}.npy") for k in ("members", "mean", "std")}


# ----------------------------------------------------------------- metrics --

def psnr_array(pred, tgt):
    mse = ((pred - tgt) ** 2).mean(axis=(1, 2, 3))
    return 10.0 * np.log10(1.0 / np.maximum(mse, 1e-12))


def ssim_array(pred, tgt):
    out = np.empty(len(pred), np.float64)
    for i in range(len(pred)):
        s = structural_similarity(pred[i], tgt[i], data_range=1.0, channel_axis=0)
        out[i] = float(np.mean(s))  # channel-averaged (scalar already)
    return out


def lpips_array(lp, pred, tgt, dev):
    vals = []
    for s in range(0, len(pred), 256):
        a = torch.from_numpy(pred[s:s + 256] * 2.0 - 1.0).to(dev)  # [-1, 1]
        b = torch.from_numpy(tgt[s:s + 256] * 2.0 - 1.0).to(dev)
        with torch.no_grad():
            v = lp(a, b).view(-1)
        vals.append(v.cpu().numpy())
    return np.concatenate(vals)


def boot_mean_ci(v, n_boot=N_BOOT, seed=BOOT_SEED):
    """Mean over patches with a 1,000-resample bootstrap CI (2.5/97.5)."""
    v = np.asarray(v, np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def boot_spearman_ci(x, y, n_boot=N_BOOT, seed=BOOT_SEED):
    """Bootstrap CI of Spearman rho over patch resamples (ranks computed once)."""
    rx = rankdata(np.asarray(x, np.float64))
    ry = rankdata(np.asarray(y, np.float64))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(n_boot, len(x)))
    a = rx[idx].astype(np.float64)
    b = ry[idx].astype(np.float64)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    rho = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return [float(np.percentile(rho, 2.5)), float(np.percentile(rho, 97.5))]


def metric_block(pred, tgt, lp, dev):
    """PSNR/SSIM/LPIPS for one prediction set: means + bootstrap CIs."""
    psnr = psnr_array(pred, tgt)
    ssim = ssim_array(pred, tgt)
    lps = lpips_array(lp, pred, tgt, dev)
    return psnr, ssim, lps, {
        "psnr": {"mean": float(psnr.mean()), "ci95": boot_mean_ci(psnr)},
        "ssim": {"mean": float(ssim.mean()), "ci95": boot_mean_ci(ssim)},
        "lpips": {"mean": float(lps.mean()), "ci95": boot_mean_ci(lps)},
    }


# --------------------------------------------------------------------- H2 ---

def weighted_auroc(y_sorted, starts, w):
    """Weighted AUROC on pre-sorted arrays (ascending score), exact tie handling.

    y_sorted: 0/1 float array in sorted order; starts: tie-group start offsets;
    w: per-sample weights in the same order. Matches sklearn.roc_auc_score with
    sample_weight (cross-checked by the caller on the point estimate)."""
    pos = w * y_sorted
    neg = w * (1.0 - y_sorted)
    wpos_g = np.add.reduceat(pos, starts)
    wneg_g = np.add.reduceat(neg, starts)
    cumneg_below = np.concatenate(([0.0], np.cumsum(wneg_g[:-1])))
    u = np.sum(wpos_g * (cumneg_below + 0.5 * wneg_g))
    tot_pos = wpos_g.sum()
    tot_neg = wneg_g.sum()
    if tot_pos == 0.0 or tot_neg == 0.0:
        return np.nan
    return u / (tot_pos * tot_neg)


def h2_analysis(std_rgb, err_rgb, tau):
    """PREREG H2 numbers on a (Nv, 60, 60) std score and error array.

    Samples H2_PIXELS pixels with seed 0 (without replacement) from the pooled
    valid pixels; AUROC point estimate + 1,000-resample bootstrap CI over
    patches (multiplicities as sample weights), seed 0; calibration
    descriptives on the same sample."""
    nv, h, w = std_rgb.shape
    pool = nv * h * w
    rng = np.random.RandomState(0)
    sel = rng.choice(pool, size=H2_PIXELS, replace=False)
    std_s = std_rgb.reshape(-1)[sel]
    err_s = err_rgb.reshape(-1)[sel]
    pid = (sel // (h * w)).astype(np.int64)   # patch of each sampled pixel
    wrong = err_s > tau

    auroc_point = float(roc_auc_score(wrong, std_s))
    order = np.argsort(std_s, kind="stable")
    s_sorted = std_s[order]
    y_sorted = wrong[order].astype(np.float64)
    pid_sorted = pid[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    wone = np.ones(len(y_sorted))
    assert np.isclose(weighted_auroc(y_sorted, starts, wone), auroc_point, atol=1e-9), \
        "weighted AUROC disagrees with sklearn"

    rng_b = np.random.RandomState(0)
    aucs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        mult = np.bincount(rng_b.randint(0, nv, size=nv), minlength=nv).astype(np.float64)
        aucs[b] = weighted_auroc(y_sorted, starts, mult[pid_sorted])
    auroc_ci = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]

    sp = float(spearmanr(std_s, err_s).statistic)

    edges = np.quantile(std_s, np.linspace(0, 1, 11))
    dec = np.digitize(std_s, edges[1:-1])
    deciles = []
    for d in range(10):
        m = dec == d
        deciles.append({
            "decile": d + 1,
            "count": int(m.sum()),
            "std_range": [float(edges[d]), float(edges[d + 1])],
            "mean_error": float(err_s[m].mean()) if m.any() else None,
            "frac_wrong": float(wrong[m].mean()) if m.any() else None,
        })

    out = {
        "tau": float(tau),
        "n_pixels_sampled": int(H2_PIXELS),
        "sampled_from_pool": int(pool),
        "frac_wrong": float(wrong.mean()),
        "overall_mean_error": float(err_s.mean()),
        "auroc": auroc_point,
        "auroc_ci95": auroc_ci,
        "spearman_std_error": sp,
        "mean_error_by_std_decile": deciles,
    }
    return out


def reliability_fig(h2, split, subtitle, path):
    dec = h2["mean_error_by_std_decile"]
    xs = [d["decile"] for d in dec if d["mean_error"] is not None]
    me = [d["mean_error"] for d in dec if d["mean_error"] is not None]
    fw = [d["frac_wrong"] for d in dec if d["mean_error"] is not None]
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.plot(xs, me, "o-", color="tab:blue", label="mean error")
    ax.axhline(h2["overall_mean_error"], ls="--", lw=1, color="tab:blue",
               alpha=0.6, label=f"overall mean error {h2['overall_mean_error']:.4f}")
    ax.set_xlabel("ensemble-std decile (per-pixel std, RGB-averaged)")
    ax.set_ylabel("mean |mean - target| (RGB avg)", color="tab:blue")
    ax.tick_params(axis="y", colors="tab:blue")
    ax.set_ylim(bottom=0)
    ax2 = ax.twinx()
    ax2.plot(xs, fw, "s--", color="tab:red", alpha=0.85, label="fraction wrong")
    ax2.set_ylabel(f"fraction wrong (err > tau = {h2['tau']:.4f})", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    ax2.set_ylim(0, 1)
    h1_, l1 = ax.get_legend_handles_labels()
    h2_, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1_ + h2_, l1 + l2, fontsize=8, loc="upper left")
    ax.set_title(f"Reliability: error by ensemble-std decile - {split}\n{subtitle}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------- H1 ---

def per_patch_ap(labels, sims):
    """Sample-wise ranking AP per patch, with sklearn's tie rule: a tied
    positive is ranked at the end of its whole tie block, so its precision is
    (#positives with score >= its own) / (#strictly greater + tie-block size).
    The mean over patches equals sklearn's
    label_ranking_average_precision_score exactly (callers assert this)."""
    n, c = labels.shape
    assert (labels.sum(axis=1) > 0).all(), "patch with no labels; AP undefined"
    aps = np.empty(n)
    for i in range(n):
        s = sims[i]
        order = np.argsort(-s, kind="stable")
        sv = s[order]
        ls = labels[i][order]                # labels sorted by score
        starts = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])
        ends = np.r_[starts[1:], c]
        block = np.repeat(np.arange(len(starts)), ends - starts)
        cum = np.cumsum(ls)
        pos = np.flatnonzero(ls > 0)          # positives in sorted order
        b = block[pos]
        k = ends[b]                           # rank: strictly greater + tie block
        poscnt = cum[ends[b] - 1]             # positives with score >= s_p
        aps[i] = (poscnt / k).sum() / ls.sum()
    return aps


def h1_clip(split, mean_all, clip, stats, valid, pixel, dev):
    """Embed translated means + real optical with CLIP (clip_embed.py's exact
    model/preprocessing), fidelity, zero-shot AP, Spearman vs pixel metrics."""
    CLIP_DIR.mkdir(parents=True, exist_ok=True)  # normally created by clip_embed.py
    n = len(mean_all)
    gen = (torch.from_numpy(np.ascontiguousarray(mean_all[i:i + CLIP_BATCH]))
           for i in range(0, n, CLIP_BATCH))
    emb_t = clip.encode(gen, n)
    np.save(CLIP_DIR / f"{split}_translated.npy", emb_t)

    p_opt = CLIP_DIR / f"{split}_optical.npy"
    if p_opt.exists():
        emb_o = np.load(p_opt)
    else:
        arr = np.load(DATA_DIR / split / "s2_rgb.npy", mmap_mode="r")
        lo, hi = band_bounds(stats["s2_rgb"], S2_KEYS)
        emb_o = clip.encode(batch_gen(arr, lo, hi), n)
        np.save(p_opt, emb_o)

    classes = json.loads((DATA_DIR / "labels.json").read_text())
    p_text = CLIP_DIR / "text.npy"
    if p_text.exists():
        text = np.load(p_text)
    else:
        prompts = [f"a satellite image of {c}." for c in classes]
        text = clip.encode_text(prompts)
        np.save(p_text, text)

    fid = (emb_t.astype(np.float32) * emb_o.astype(np.float32)).sum(1)  # cosine
    fv = fid[valid].astype(np.float64)

    labels = np.load(DATA_DIR / split / "labels.npy").astype(np.int64)
    sims = emb_t[valid].astype(np.float32) @ text.astype(np.float32).T
    lv = labels[valid]
    aps = per_patch_ap(lv, sims)
    ap_mean = float(label_ranking_average_precision_score(lv, sims))
    assert np.isclose(aps.mean(), ap_mean, atol=1e-9), "per-patch AP disagrees with sklearn"

    out = {
        "clip_model": "open_clip ViT-L-14-quickgelu, pretrained=openai (clip_embed.py)",
        "translated_embeddings": str(CLIP_DIR / f"{split}_translated.npy"),
        "optical_embeddings": str(p_opt),
        "semantic_fidelity": {"mean": float(fv.mean()), "ci95": boot_mean_ci(fv)},
        "clip_zero_shot_ap_translated": {
            "mean": ap_mean, "ci95": boot_mean_ci(aps),
            "n_patches": int(len(fv)),
        },
        "spearman_vs_fidelity": {},
    }
    for name, arr in pixel.items():
        rho = float(spearmanr(arr, fv).statistic)
        out["spearman_vs_fidelity"][name] = {
            "rho": rho, "ci95": boot_spearman_ci(arr, fv)}
    out["h1_decision"] = {
        "rule": "PREREG H1: supported only if |rho(PSNR, fidelity)| < 0.3 "
                "and |rho(SSIM, fidelity)| < 0.3 (test patches; LPIPS reported only)",
        "supported": (abs(out["spearman_vs_fidelity"]["psnr"]["rho"]) < 0.3
                      and abs(out["spearman_vs_fidelity"]["ssim"]["rho"]) < 0.3),
    }
    return out, fv


def psnr_fidelity_fig(psnr, fid, split, rho, ci, path):
    fig, ax = plt.subplots(figsize=(4.9, 3.9))
    ax.scatter(psnr, fid, s=5, alpha=0.25, linewidths=0)
    ax.set_xlabel("PSNR of ensemble mean (dB)")
    ax.set_ylabel("semantic fidelity (CLIP cosine)")
    ax.set_title(f"{split}: PSNR vs semantic fidelity\n"
                 f"Spearman rho = {rho:.3f}, bootstrap CI95 [{ci[0]:.3f}, {ci[1]:.3f}]",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ grid ----

def example_grid(split, rows, patch_ids, stats, members, mean_all, std_rgb,
                 tgt, err_rgb, wrong, tau, path):
    """6 test patches picked with seed 0 (not cherry-picked).
    Columns: SAR false colour | 3 members | mean | std | target | error | wrong mask."""
    s1 = np.load(DATA_DIR / split / "s1_20m.npy", mmap_mode="r")
    sar_stats = {**{k: stats["s1_20m"][k] for k in ("VV", "VH")},
                 "VV-VH": stats["s1_20m_vv_minus_vh"]["VV-VH"]}
    lo, hi = band_bounds(sar_stats, ("VV", "VH", "VV-VH"))
    fc = next(sar_batch_gen(np.asarray(s1[rows]), lo, hi)).numpy().transpose(0, 2, 3, 1)

    mem = members[rows]                                  # (6, 3, 3, 60, 60)
    mean = mean_all[rows]
    std = std_rgb[rows]                                  # RGB-averaged score
    tgt_s = tgt[rows]
    err = err_rgb[rows]
    wr = wrong[rows]
    vmax_std = float(std.max())
    vmax_err = float(err.max())

    titles = ["SAR (VV, VH, VV-VH)", "member seed 0", "member seed 1",
              "member seed 2", "ensemble mean", "member std (RGB avg)",
              "target S2 RGB", "|mean - target| (RGB avg)",
              f"wrong mask (err > tau = {tau:.3f})"]
    fig, axes = plt.subplots(GRID_N, len(titles), figsize=(2.02 * len(titles), 2.02 * GRID_N + 0.4))
    for r in range(GRID_N):
        imgs = [fc[r], mem[r, 0].transpose(1, 2, 0), mem[r, 1].transpose(1, 2, 0),
                mem[r, 2].transpose(1, 2, 0), mean[r].transpose(1, 2, 0)]
        for c, img in enumerate(imgs):
            axes[r, c].imshow(img)
        axes[r, 5].imshow(std[r], cmap="inferno", vmin=0.0, vmax=vmax_std)
        axes[r, 6].imshow(tgt_s[r].transpose(1, 2, 0))
        axes[r, 7].imshow(err[r], cmap="magma", vmin=0.0, vmax=vmax_err)
        axes[r, 8].imshow(wr[r].astype(float), cmap="gray", vmin=0.0, vmax=1.0)
        for c in range(len(titles)):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=8)
        axes[r, 0].set_ylabel(patch_ids[r], fontsize=6, rotation=0,
                              ha="right", va="center", labelpad=28)
    fig.suptitle(f"test examples, seed-0 pick of {GRID_N} valid patches - "
                 "std/error share one colour scale each", fontsize=10, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------- main ---

def get_tau(split):
    """tau = 75th percentile of per-pixel error over all VALIDATION valid
    pixels (PREREG H2). Computed in the validation run, stored in its JSON,
    read back for the test run."""
    p = RESULTS_DIR / "translation_validation.json"
    if split == "validation":
        return None  # computed by the caller from validation errors
    if not p.exists():
        raise SystemExit("test needs tau from the validation run: "
                         "run `python3 eval_translation.py` first "
                         f"({p} not found)")
    prev = json.loads(p.read_text())
    return float(prev["h2_tau_validation_error_p75"])


def evaluate_split(split, meta, stats, dev, log=print):
    t0 = time.time()
    timings = {}
    n = len(meta)
    valid = meta["valid"].to_numpy(dtype=bool)
    nv = int(valid.sum())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log(f"\n=== {split}: {n:,} rows, {nv:,} valid ===")

    # ---- inference: all rows, idx-aligned ----
    log("  translating with the 3-seed ensemble (eval mode) ...")
    t = time.time()
    members = run_members(split, stats, dev, log)
    mean_all = members.mean(axis=1)                     # float32
    std_all = members.std(axis=1)                       # per-pixel, per-channel, ddof=0
    out_paths = save_translations(split, members, mean_all, std_all)
    timings["inference_sec"] = time.time() - t
    log(f"  saved {out_paths['members']} etc. ({timings['inference_sec']:.1f}s)")

    tgt = load_target(split, stats)
    mean_v, tgt_v, std_v = mean_all[valid], tgt[valid], std_all[valid]
    err_all = np.abs(mean_all - tgt).mean(axis=1)       # (N, 60, 60) RGB-avg error
    err_v = err_all[valid]

    # ---- tau ----
    if split == "validation":
        tau = float(np.percentile(err_v, TAU_PCT))
        log(f"  tau (p{TAU_PCT} of validation per-pixel error) = {tau:.6f}")
    else:
        tau = get_tau(split)
        log(f"  tau read from results/translation_validation.json = {tau:.6f}")

    # ---- pixel metrics: ensemble mean + each member ----
    log("  pixel metrics (PSNR, SSIM, LPIPS) on valid patches ...")
    t = time.time()
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    psnr_m, ssim_m, lps_m, block_mean = metric_block(mean_v, tgt_v, lp, dev)
    blocks = {"ensemble_mean": block_mean}
    for k, seed in enumerate(SEEDS):
        p_, s_, l_, b_ = metric_block(members[valid][:, k], tgt_v, lp, dev)
        blocks[f"member_seed{seed}"] = b_
        log(f"    member seed {seed}: PSNR {b_['psnr']['mean']:.2f}  "
            f"SSIM {b_['ssim']['mean']:.4f}  LPIPS {b_['lpips']['mean']:.4f}")
    del lp
    torch.cuda.empty_cache()
    timings["pixel_metrics_sec"] = time.time() - t
    log(f"    ensemble mean: PSNR {block_mean['psnr']['mean']:.2f}  "
        f"SSIM {block_mean['ssim']['mean']:.4f}  LPIPS {block_mean['lpips']['mean']:.4f} "
        f"({timings['pixel_metrics_sec']:.1f}s)")

    # ---- H2 ----
    log("  H2: disagreement vs wrong pixels ...")
    t = time.time()
    std_rgb_v = std_v.mean(axis=1)                      # score: std averaged over RGB
    h2 = h2_analysis(std_rgb_v, err_v, tau)
    timings["h2_sec"] = time.time() - t
    log(f"    AUROC {h2['auroc']:.4f} CI95 [{h2['auroc_ci95'][0]:.4f}, "
        f"{h2['auroc_ci95'][1]:.4f}]  Spearman(std, err) {h2['spearman_std_error']:.4f}")
    fig_path = RESULTS_DIR / f"translation_{split}_reliability.png"
    subtitle = ("validation preview - tau set on this split"
                if split == "validation" else
                "PREREG H2: tau from validation, pixels sampled with seed 0")
    reliability_fig(h2, split, subtitle, fig_path)
    h2["reliability_fig"] = str(fig_path)
    h2["std_definition"] = "per-pixel std across the 3 seed members, averaged over RGB"
    h2["wrong_definition"] = f"|mean - target| (RGB avg) > tau = p{TAU_PCT} of validation error"
    if split == "test":
        h2["prereg_decision"] = {
            "rule": "PREREG H2: supported if AUROC point estimate >= 0.75",
            "supported": bool(h2["auroc"] >= 0.75),
        }

    # ---- H1 ----
    log("  H1: CLIP embeddings + semantic fidelity ...")
    t = time.time()
    clip = Clip()
    h1, fid_v = h1_clip(split, mean_all, clip, stats, valid,
                        {"psnr": psnr_m, "ssim": ssim_m, "lpips": lps_m}, dev)
    del clip
    torch.cuda.empty_cache()
    timings["h1_clip_sec"] = time.time() - t
    log(f"    fidelity mean {h1['semantic_fidelity']['mean']:.4f}  "
        f"zero-shot AP {h1['clip_zero_shot_ap_translated']['mean']:.4f}")
    for k, v in h1["spearman_vs_fidelity"].items():
        log(f"    Spearman({k}, fidelity) = {v['rho']:.4f}  CI95 "
            f"[{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")
    fig_path = RESULTS_DIR / f"translation_{split}_psnr_fidelity.png"
    psnr_fidelity_fig(psnr_m, fid_v, split,
                      h1["spearman_vs_fidelity"]["psnr"]["rho"],
                      h1["spearman_vs_fidelity"]["psnr"]["ci95"], fig_path)
    h1["psnr_fidelity_fig"] = str(fig_path)
    if split == "validation":
        h1["note"] = "validation preview; PREREG H1 is evaluated across test patches"

    # ---- example grid (test only) ----
    grid_path = None
    if split == "test":
        rng = np.random.RandomState(0)
        vrows = np.flatnonzero(valid)
        rows = rng.choice(vrows, size=GRID_N, replace=False)
        patch_ids = list(meta.iloc[rows]["patch_id"])
        grid_path = RESULTS_DIR / "translation_test_grid.png"
        example_grid(split, rows, patch_ids, stats, members, mean_all,
                     std_all.mean(axis=1), tgt, err_all, err_all > tau, tau, grid_path)
        log(f"  example grid -> {grid_path}")

    # ---- JSON ----
    result = {
        "script": "eval_translation.py",
        "split": split,
        "prereg": "PREREG.md (H1: pixel metrics vs semantic fidelity; "
                  "H2: ensemble std flags wrong pixels)",
        "ensemble": {"seeds": list(SEEDS), "mode": ENSEMBLE_NOTE,
                     "generator": str(CKPT_ROOT / "seed{0,1,2}" / "G_final.pt"),
                     "std_ddof": 0},
        "preprocessing": ("input: VV, VH clipped to train p1/p99, [-1, 1], "
                          "reflect-pad 2 -> 64x64; output cropped to 60x60, "
                          "[0, 1]; target: s2_rgb clipped to train p1/p99, [0, 1]"),
        "n_patches": int(n),
        "n_valid": nv,
        "outputs": out_paths,
        "pixel_metrics": blocks,
        "h2_tau_validation_error_p75": tau,
        "h2": h2,
        "h1": h1,
        "example_grid": str(grid_path) if grid_path else None,
        "bootstrap": {"n_resamples": N_BOOT, "seed": BOOT_SEED,
                      "unit": "patches (valid rows of the split)"},
        "runtime_sec": {},
        "total_runtime_sec": 0.0,
    }
    if split == "test":
        result["h2"]["tau_source"] = "results/translation_validation.json (validation run)"
    timings["total_sec"] = time.time() - t0
    result["runtime_sec"] = {k: float(v) for k, v in timings.items()}
    result["total_runtime_sec"] = float(timings["total_sec"])

    out_json = RESULTS_DIR / f"translation_{split}.json"
    out_json.write_text(json.dumps(result, indent=2, allow_nan=False, default=str) + "\n")
    log(f"  wrote {out_json} (total {timings['total_sec']:.1f}s)")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["validation"],
                        choices=["validation", "test"],
                        help="default: validation only (test needs the "
                             "validation run's tau; PREREG: test is used once)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    dev = torch.device("cuda")

    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())
    meta_split = load_split_meta()
    t_start = time.time()
    for split in args.splits:
        evaluate_split(split, meta_split[split], stats, dev)
    print(f"\nAll done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
