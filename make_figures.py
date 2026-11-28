#!/usr/bin/env python3
"""Paper figures, generated only from results/*.json and the saved arrays -
no hand-typed numbers anywhere.

Writes PDFs to paper/figs/: no figure titles, colourblind-safe Okabe-Ito
palette, one consistent font (DejaVu Sans 8 pt), single-column 3.3 in or
full-width 6.9 in figures.

  example_grid.pdf        6 test patches (seed-0 pick, as in the eval), 9 panels
  reliability.pdf         H2: error by ensemble-std decile (translation_test.json)
  psnr_fidelity.pdf       per-patch PSNR vs CLIP fidelity + rho from the JSON
  zeroshot_bars.pdf       mAP and retrieval AP per input, prior and chance lines
  season.pdf              mAP / retrieval AP by season for (b), (c), (d)
  per_class_heatmap.pdf   per-class retrieval AP, inputs x 19 classes (appendix)

If results/diffusion_test.json exists, the diffusion mean joins the bar
chart and the season plot; otherwise it is left out without failing.

usage: python3 make_figures.py
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clip_embed import (DATA_DIR, OUT_DIR as CLIP_DIR, band_bounds, load_split_meta,
                        sar_batch_gen)
from eval_translation import TRANS_DIR, load_target, psnr_array

REPO = Path(__file__).resolve().parent
RESULTS = REPO / "results"
FIGS = REPO / "paper" / "figs"

SINGLE, FULL = 3.3, 6.9
SEASONS = ("DJF", "MAM", "JJA", "SON")

# Okabe-Ito, colourblind-safe
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00",
      "pink": "#CC79A7", "grey": "#999999"}
COLORS = {"a_clip_sar_raw": OI["grey"], "b_clip_translated": OI["blue"],
          "c_route2_ensemble": OI["orange"], "d_clip_optical": OI["green"],
          "diffusion_mean": OI["vermillion"]}
LABELS = {"a_clip_sar_raw": "CLIP raw SAR (a)", "b_clip_translated": "CLIP translation (b)",
          "c_route2_ensemble": "route 2 (c)", "d_clip_optical": "CLIP optical (d)",
          "route1_member_seed0": "route 1 s0", "route1_member_seed1": "route 1 s1",
          "route1_member_seed2": "route 1 s2", "route2_member_seed0": "route 2 s0",
          "route2_member_seed1": "route 2 s1", "route2_member_seed2": "route 2 s2",
          "route2_ensemble_frac0.5": "route 2 @50%", "route2_ensemble_frac0.25": "route 2 @25%",
          "route2_ensemble_10m": "route 2 10 m", "diffusion_mean": "diffusion mean"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.0, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def load(name):
    return json.loads((RESULTS / name).read_text())


def maybe_load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def label(key):
    return LABELS.get(key, key)


# ----------------------------------------------------------- example grid ----

def fig_example_grid(tr_test):
    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())
    valid = load_split_meta()["test"]["valid"].to_numpy(dtype=bool)
    rng = np.random.RandomState(0)                      # as in the eval script
    rows = rng.choice(np.flatnonzero(valid), size=6, replace=False)

    members = np.asarray(np.load(TRANS_DIR / "test_members.npy", mmap_mode="r")[rows],
                         np.float32)
    mean = np.asarray(np.load(TRANS_DIR / "test_mean.npy", mmap_mode="r")[rows], np.float32)
    std = np.asarray(np.load(TRANS_DIR / "test_std.npy", mmap_mode="r")[rows],
                     np.float32).mean(axis=1)
    tgt = load_target("test", stats)[rows]
    err = np.abs(mean - tgt).mean(axis=1)
    tau = tr_test["h2"]["tau"]
    wrong = err > tau

    s1 = np.load(DATA_DIR / "test" / "s1_20m.npy", mmap_mode="r")
    sar_stats = {**{k: stats["s1_20m"][k] for k in ("VV", "VH")},
                 "VV-VH": stats["s1_20m_vv_minus_vh"]["VV-VH"]}
    lo, hi = band_bounds(sar_stats, ("VV", "VH", "VV-VH"))
    fc = next(sar_batch_gen(np.asarray(s1[rows]), lo, hi)).numpy().transpose(0, 2, 3, 1)

    vmax_std, vmax_err = float(std.max()), float(err.max())
    n_col, n_row = 9, 6
    fig, axes = plt.subplots(n_row, n_col, figsize=(FULL, FULL / n_col * n_row + 0.55))
    for r in range(n_row):
        imgs = [fc[r], members[r, 0].transpose(1, 2, 0), members[r, 1].transpose(1, 2, 0),
                members[r, 2].transpose(1, 2, 0), mean[r].transpose(1, 2, 0)]
        for c, img in enumerate(imgs):
            axes[r, c].imshow(img)
        axes[r, 5].imshow(std[r], cmap="inferno", vmin=0.0, vmax=vmax_std)
        axes[r, 6].imshow(tgt[r].transpose(1, 2, 0))
        axes[r, 7].imshow(err[r], cmap="magma", vmin=0.0, vmax=vmax_err)
        axes[r, 8].imshow(wrong[r].astype(float), cmap="gray", vmin=0.0, vmax=1.0)
        for c in range(n_col):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    heads = ["SAR (VV, VH, VV-VH)", "member s0", "member s1", "member s2",
             "ensemble mean", "member std", "target", "|mean - target|",
             f"wrong mask (err > tau)"]
    for c, h in enumerate(heads):
        axes[0, c].set_title(h, fontsize=6.5, pad=2.5)
    fig.colorbar(axes[0, 5].images[0], ax=axes[:, 5].tolist(), shrink=0.7,
                 pad=0.03, label="std (RGB avg)")
    fig.colorbar(axes[0, 7].images[0], ax=axes[:, 7].tolist(), shrink=0.7,
                 pad=0.03, label="error (RGB avg)")
    fig.savefig(FIGS / "example_grid.pdf")
    plt.close(fig)


# -------------------------------------------------------------- reliability --

def fig_reliability(tr_test):
    h2 = tr_test["h2"]
    dec = h2["mean_error_by_std_decile"]
    xs = [d["decile"] for d in dec if d["mean_error"] is not None]
    me = [d["mean_error"] for d in dec if d["mean_error"] is not None]
    fw = [d["frac_wrong"] for d in dec if d["mean_error"] is not None]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
    ax.plot(xs, me, "o-", ms=3, lw=1, color=OI["blue"],
            label="mean error")
    ax.axhline(h2["overall_mean_error"], ls="--", lw=0.8, color=OI["blue"],
               alpha=0.6, label="overall mean error")
    ax.set_xlabel("ensemble-std decile")
    ax.set_ylabel("mean |mean - target|", color=OI["blue"])
    ax.tick_params(axis="y", colors=OI["blue"])
    ax2 = ax.twinx()
    ax2.plot(xs, fw, "s--", ms=3, lw=1, color=OI["vermillion"],
             label=f"fraction wrong")
    ax2.set_ylabel(f"fraction wrong (err > tau)", color=OI["vermillion"])
    ax2.tick_params(axis="y", colors=OI["vermillion"])
    ax2.set_ylim(0, 1)
    h1, l1 = ax.get_legend_handles_labels()
    h2_, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2_, l1 + l2, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "reliability.pdf")
    plt.close(fig)


# ------------------------------------------------------- PSNR vs fidelity ---

def fig_psnr_fidelity(tr_test):
    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())
    valid = load_split_meta()["test"]["valid"].to_numpy(dtype=bool)
    mean_v = np.asarray(np.load(TRANS_DIR / "test_mean.npy", mmap_mode="r")[valid],
                        np.float32)
    tgt_v = load_target("test", stats)[valid]
    psnr = psnr_array(mean_v, tgt_v)
    emb_t = np.load(CLIP_DIR / "test_translated.npy").astype(np.float32)[valid]
    emb_o = np.load(CLIP_DIR / "test_optical.npy").astype(np.float32)[valid]
    fid = (emb_t * emb_o).sum(1)
    rho = tr_test["h1"]["spearman_vs_fidelity"]["psnr"]

    fig, ax = plt.subplots(figsize=(SINGLE, 2.7))
    ax.scatter(psnr, fid, s=2, alpha=0.2, color=OI["grey"], linewidths=0,
               rasterized=True)
    ax.set_xlabel("PSNR of ensemble mean (dB)")
    ax.set_ylabel("semantic fidelity (CLIP cosine)")
    ax.text(0.03, 0.04, f"Spearman $\\rho$ = {rho['rho']:.2f}\n"
            f"95% CI [{rho['ci95'][0]:.2f}, {rho['ci95'][1]:.2f}]",
            transform=ax.transAxes, fontsize=7, va="bottom")
    fig.tight_layout()
    fig.savefig(FIGS / "psnr_fidelity.pdf", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ bars ----

def fig_zeroshot_bars(zs, diff):
    keys = [k for k, v in zs["inputs"].items() if "skipped" not in v]
    names = [label(k) for k in keys]
    mapv = [zs["inputs"][k]["map"] for k in keys]
    mlo = [zs["inputs"][k]["map_ci95"][0] for k in keys]
    mhi = [zs["inputs"][k]["map_ci95"][1] for k in keys]
    rap = [zs["inputs"][k]["retrieval_ap_macro"] for k in keys]
    rlo = [zs["inputs"][k]["retrieval_ap_ci95"][0] for k in keys]
    rhi = [zs["inputs"][k]["retrieval_ap_ci95"][1] for k in keys]
    cols = [COLORS.get(k, OI["sky"]) for k in keys]
    if diff is not None:
        d = diff["secondary"]["diffusion_mean"]
        keys = keys + ["diffusion_mean"]
        names.append(label("diffusion_mean"))
        mapv.append(d["map"]["mean"]); mlo.append(d["map"]["ci95"][0]); mhi.append(d["map"]["ci95"][1])
        rap.append(d["retrieval_ap_macro"]["mean"])
        rlo.append(d["retrieval_ap_macro"]["ci95"][0])
        rhi.append(d["retrieval_ap_macro"]["ci95"][1])
        cols.append(COLORS["diffusion_mean"])
    xs = np.arange(len(keys))

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.0))
    for ax, vals, lo, hi, ylab in (
            (axes[0], mapv, mlo, mhi, "sample-wise mAP"),
            (axes[1], rap, rlo, rhi, "class-wise retrieval AP")):
        ax.bar(xs, vals, color=cols, edgecolor=OI["black"], linewidth=0.3)
        ax.errorbar(xs, vals, yerr=[np.array(vals) - np.array(lo),
                                    np.array(hi) - np.array(vals)],
                    fmt="none", ecolor=OI["black"], elinewidth=0.6, capsize=1.8)
        ax.set_ylabel(ylab)
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=60, ha="right", fontsize=6.5)
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="x", length=0)
    base = zs["baselines"]
    axes[0].axhline(base["train_label_frequency_prior"], ls="--", lw=0.8,
                    color=OI["black"], label="train prior")
    axes[0].legend(fontsize=6.5)
    axes[1].axhline(base["retrieval_chance_prevalence"], ls=":", lw=0.8,
                    color=OI["black"], label="chance (prevalence)")
    axes[1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGS / "zeroshot_bars.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- season ----

def fig_season(zs, diff):
    rows = zs["failure_analysis"]["season"]
    inputs = list(dict.fromkeys(r["input"] for r in rows))
    if diff is not None:
        inputs = inputs + ["diffusion_mean"]
        rows = rows + [dict(r, input="diffusion_mean")
                       for r in diff["secondary"]["season"]]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7))
    for ax, mkey, ylab in ((axes[0], "map", "sample-wise mAP"),
                           (axes[1], "retrieval_ap_macro", "retrieval AP (macro)")):
        for key in inputs:
            by = {r["season"]: r[mkey] for r in rows if r["input"] == key}
            ax.plot(SEASONS, [by.get(s, np.nan) for s in SEASONS], "o-",
                    ms=3, lw=1, color=COLORS.get(key, OI["sky"]), label=label(key))
        ax.set_xlabel("season")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "season.pdf")
    plt.close(fig)


# --------------------------------------------------------------- heatmap ----

def fig_per_class_heatmap(zs):
    classes = json.loads((DATA_DIR / "labels.json").read_text())
    keys = [k for k, v in zs["inputs"].items() if "skipped" not in v]
    data = np.full((len(keys), len(classes)), np.nan)
    for r, k in enumerate(keys):
        for c, cls in enumerate(classes):
            v = zs["inputs"][k]["per_class_ap"].get(cls)
            if v is not None:
                data[r, c] = v
    fig, ax = plt.subplots(figsize=(FULL, 0.42 * len(keys) + 1.9))
    im = ax.imshow(data, aspect="auto", cmap="viridis", vmin=0.0)
    short = [c[:20] + "…" if len(c) > 20 else c for c in classes]
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([label(k) for k in keys], fontsize=6.5)
    for r in range(len(keys)):
        for c in range(len(classes)):
            if np.isfinite(data[r, c]):
                ax.text(c, r, f"{data[r, c]:.2f}", ha="center", va="center",
                        fontsize=4.5,
                        color="white" if data[r, c] < 0.55 * np.nanmax(data) else "black")
    fig.colorbar(im, ax=ax, shrink=0.85, label="class-wise retrieval AP")
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIGS / "per_class_heatmap.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ main ----

def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    tr_test = load("translation_test.json")
    zs_test = load("zeroshot_test.json")
    diff = maybe_load("diffusion_test.json")

    fig_example_grid(tr_test)
    fig_reliability(tr_test)
    fig_psnr_fidelity(tr_test)
    fig_zeroshot_bars(zs_test, diff)
    fig_season(zs_test, diff)
    fig_per_class_heatmap(zs_test)

    made = sorted(p.name for p in FIGS.glob("*.pdf"))
    print(f"wrote {len(made)} PDFs to {FIGS}:")
    for name in made:
        print(f"  {name}")
    if diff is None:
        print("results/diffusion_test.json not found: diffusion left out of the "
              "bar chart and season plot (rerun after diffusion sampling)")


if __name__ == "__main__":
    main()
