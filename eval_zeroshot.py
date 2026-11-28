#!/usr/bin/env python3
"""Zero-shot classification and text -> image retrieval for all inputs, per
PREREG.md: H3 ((a) < (b) < (d) on sample-wise mAP), H4 ((c) > (b) on
sample-wise mAP and class-wise retrieval AP), plus the secondary and
exploratory analyses. Test is opt-in: the default run is validation only.

Inputs (valid patches only, row-aligned with idx; every embedding is loaded
as float32 and re-L2-normalised, text included):
  (a) clip_l14/{split}_sar_raw.npy     CLIP on the SAR false colour
  (b) clip_l14/{split}_translated.npy  CLIP on the pix2pix ensemble mean
  (c) route 2: the L2-normalised mean of the seed 0/1/2 embeddings in
      ~/data/route2/seed{S}_frac1.0_s1-20m/{split}.npy (copied from
      gs://sarosetta-chahat/ckpt/route2/ if missing; if they are not there,
      (c) is skipped and the JSON says so)
  (d) clip_l14/{split}_optical.npy     CLIP on real optical (upper bound)
  text: clip_l14/text.npy              19 prompts, clip_embed.py format

Metrics: sample-wise mAP (LRAP), class-wise retrieval AP (macro over classes
present in the split), macro R-precision (for each class, precision at
top-n_pos images). Baselines: random label ranking (100 permutations,
RandomState(0)), train label-frequency prior, retrieval chance (= class
prevalence, macro).

Hypotheses, test only: paired bootstrap over patches, 10,000 resamples,
seed 0, 95% CIs of differences - every hypothesis CI uses the 10,000-
resample bootstrap, H4's retrieval AP included (both macro APs are
recomputed per resample on the same patches); the PREREG decision rules
are applied verbatim and the outcome fields are written to the JSON.
The script refuses to run on test unless all three route-2 seed
embeddings are present (after one bucket-copy attempt), because H3 and
H4 must come from a single complete test run. Per-input descriptive CIs
(the bar chart and the 'inputs' JSON section) and all secondary numbers
use 1,000 resamples.

Secondary (labelled "secondary" in the JSON): single members of each route
(route-1 members are CLIP-embedded here from
~/data/translations/{split}_members.npy with clip_embed.py's own Clip class
and preprocessing; route-2 seeds separately), route-2 ablation at 50% and
25% of train, and the 10 m exploratory route-2 run (each the L2-normalised
mean of whichever seeds exist).

Failure analysis for (b), (c), (d): per-class AP for every input, and
sample-wise mAP + retrieval AP per season (DJF/MAM/JJA/SON) and for the
Alpine countries (Austria, Switzerland, Kosovo) vs the rest.

Exploratory: does route-1 disagreement flag semantic failure? AUROC of the
per-patch mean ensemble std for detecting the bottom quartile of semantic
fidelity (cosine between the (b) and (d) embeddings); the quartile
threshold comes from validation (stored in zeroshot_validation.json; the
test run reads it back or recomputes it from the validation embeddings).

Outputs: results/zeroshot_{split}.json (every number), CSV tables
(results/zeroshot_{split}_{inputs,per_class_ap,season,alpine}.csv) and
figures (results/zeroshot_{split}_bars.png, _per_class_heatmap.png,
_season.png).

usage: python3 eval_zeroshot.py [--splits validation] [--splits validation test]
"""

import argparse
import json
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (average_precision_score,
                             label_ranking_average_precision_score,
                             roc_auc_score)

from clip_embed import (BATCH as CLIP_BATCH, Clip, DATA_DIR, OUT_DIR as CLIP_DIR,
                        baselines, load_split_meta)
from eval_translation import per_patch_ap  # identical sample-wise AP definition

REPO = Path(__file__).resolve().parent
RESULTS_DIR = REPO / "results"
TRANS_DIR = Path("~/data/translations").expanduser()
ROUTE2_DIR = Path("~/data/route2").expanduser()
ROUTE2_GS = "gs://sarosetta-chahat/ckpt/route2"

SEEDS = (0, 1, 2)
ALPINE = ("Austria", "Switzerland", "Kosovo")
SEASONS = ("DJF", "MAM", "JJA", "SON")
N_BOOT_HYP = 10_000       # hypothesis CIs on test: paired bootstrap, PREREG stats
N_BOOT_CI = 1_000         # per-input descriptive CIs (bars/JSON); secondary numbers
BOOT_SEED = 0

PRIMARY = [
    ("a_clip_sar_raw", "CLIP raw SAR (a)"),
    ("b_clip_translated", "CLIP translation (b)"),
    ("c_route2_ensemble", "route 2 encoder (c)"),
    ("d_clip_optical", "CLIP optical (d)"),
]


# ------------------------------------------------------------------ helpers --

def l2n(x):
    """float32 + re-L2-normalise rows (every embedding gets this on load)."""
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_emb(path, valid):
    emb = np.load(path)                      # (N, 768), idx-aligned
    return l2n(emb[valid])


def boot_ci(v, n_boot, seed=BOOT_SEED):
    """Bootstrap CI (2.5/97.5) of the mean over patches."""
    rng = np.random.RandomState(seed)
    v = np.asarray(v, np.float64)
    n = len(v)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = v[rng.randint(0, n, n)].mean()
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_diff_ci(x, y, n_boot=N_BOOT_HYP, seed=BOOT_SEED):
    """Paired bootstrap over patches: CI of mean(x) - mean(y)."""
    d = np.asarray(x, np.float64) - np.asarray(y, np.float64)
    rng = np.random.RandomState(seed)
    n = len(d)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = d[rng.randint(0, n, n)].mean()
    return float(d.mean()), [float(np.percentile(means, 2.5)),
                             float(np.percentile(means, 97.5))]


# ------------------------------------------------------------------ metrics --

def class_ap_fast(lab, sims):
    """Macro class-wise retrieval AP over classes present in `lab`, with exact
    tie handling (matches sklearn.average_precision_score; asserted in
    eval_input). Used inside bootstraps where sklearn is too slow."""
    n_pos = lab.sum(axis=0)
    aps = []
    for c in np.flatnonzero(n_pos > 0):
        order = np.argsort(-sims[:, c], kind="stable")
        sv = sims[order, c]
        ls = lab[order, c].astype(np.float64)
        starts = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])
        tp_g = np.add.reduceat(ls, starts)               # positives per tie group
        prec_g = np.cumsum(tp_g) / np.cumsum(np.diff(np.r_[starts, len(ls)]))
        aps.append(float((prec_g * tp_g).sum() / n_pos[c]))
    return float(np.mean(aps)) if aps else float("nan")


def retrieval_ap_sklearn(lab, sims, classes):
    """Per-class AP (sklearn, authoritative) for classes present; dict keyed
    by class name."""
    n_pos = lab.sum(axis=0)
    return {classes[c]: float(average_precision_score(lab[:, c], sims[:, c]))
            for c in np.flatnonzero(n_pos > 0)}


def r_precision_macro(lab, sims):
    """For each present class: precision among its top-n_pos ranked images."""
    n_pos = lab.sum(axis=0)
    vals = []
    for c in np.flatnonzero(n_pos > 0):
        order = np.argsort(-sims[:, c], kind="stable")
        top = lab[order[:n_pos[c]], c]
        vals.append(top.sum() / n_pos[c])
    return float(np.mean(vals))


def eval_input(emb, labels, text, classes):
    """All metrics for one input; returns metrics dict + per-patch arrays."""
    sims = emb @ text.T
    ap = per_patch_ap(labels, sims)                       # per-patch sample-wise AP
    lrap = float(label_ranking_average_precision_score(labels, sims))
    assert np.isclose(ap.mean(), lrap, atol=1e-9)
    per_class = retrieval_ap_sklearn(labels, sims, classes)
    retr = float(np.mean(list(per_class.values())))
    assert np.isclose(class_ap_fast(labels, sims), retr, atol=1e-6)
    return {"sims": sims, "ap": ap,
            "metrics": {"map": lrap,
                        "retrieval_ap_macro": retr,
                        "r_precision_macro": r_precision_macro(labels, sims),
                        "per_class_ap": per_class}}


# ------------------------------------------------------------------ route 2 --

def route2_file(frac, res, seed, split):
    return ROUTE2_DIR / f"seed{seed}_frac{frac}_s1-{res}" / f"{split}.npy"


def fetch_route2_gs(frac, res, split, log, tried):
    """Copy seed embeddings from the bucket if missing; one attempt per
    (frac, res) so an absent bucket is only probed once."""
    key = (str(frac), res)
    if key in tried:
        return False
    tried.add(key)
    ok = True
    for seed in SEEDS:
        dst = route2_file(frac, res, seed, split)
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run(
                ["gsutil", "cp", f"{ROUTE2_GS}/seed{seed}_frac{frac}_s1-{res}/{split}.npy", str(dst)],
                capture_output=True, timeout=600)
            if r.returncode != 0 or not dst.exists():
                ok = False
        except Exception as e:  # gsutil missing, network, ...
            log(f"    gsutil copy failed (frac {frac}, s1-{res}): {e}")
            ok = False
    if not ok:
        log(f"    route2 not available: no local files and gs://{ROUTE2_GS.split('gs://')[1]} "
            f"has no seed*_frac{frac}_s1-{res}/{split}.npy")
    return ok


def load_route2_ensemble(split, valid, frac, res, seeds=SEEDS, require_all=True):
    """L2-normalised mean of the available seed embeddings (None if not all
    required seeds are present)."""
    files = [route2_file(frac, res, s, split) for s in seeds]
    have = [(s, f) for s, f in zip(seeds, files) if f.exists()]
    if require_all and len(have) != len(files):
        return None
    if not have:
        return None
    embs = [l2n(np.load(f)[valid]) for _, f in have]
    return l2n(np.mean(embs, axis=0)), [s for s, _ in have]


def embed_route1_members(split, valid, dev, log):
    """CLIP-embed each pix2pix member's translation (clip_embed.py's model
    and preprocessing); returns {key: (Nv, 768) float32, L2-normalised}."""
    members = np.load(TRANS_DIR / f"{split}_members.npy", mmap_mode="r")
    n = len(members)
    clip = Clip()
    out = {}
    for k, seed in enumerate(SEEDS):
        t = time.time()

        def gen(k=k):
            for i in range(0, n, CLIP_BATCH):
                b = np.array(members[i:i + CLIP_BATCH, k], dtype=np.float32)
                yield torch.from_numpy(np.ascontiguousarray(b))

        emb = clip.encode(gen(), n)
        out[f"route1_member_seed{seed}"] = l2n(emb[valid])
        log(f"    route 1 member seed {seed} CLIP-embedded ({time.time() - t:.1f}s)")
    del clip
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------- failure analysis ----

def breakdown_rows(keys, sims_by, labels, groups, group_name, group_values):
    """mAP + macro retrieval AP of each input within each group."""
    rows = []
    for key in keys:
        for gval, gmask in zip(group_values, groups):
            if not gmask.any():
                continue
            lab = labels[gmask]
            sims = sims_by[key][gmask]
            rows.append({"input": key, group_name: gval, "n": int(gmask.sum()),
                         "map": float(label_ranking_average_precision_score(lab, sims)),
                         "retrieval_ap_macro": class_ap_fast(lab, sims)})
    return rows


# ------------------------------------------------------------- exploratory --

def exploratory_route1_std(split, valid, emb_b, emb_d, log):
    """AUROC of the per-patch mean ensemble std (route-1 disagreement) for
    flagging patches in the bottom quartile of semantic fidelity. The
    threshold comes from validation."""
    std = np.asarray(np.load(TRANS_DIR / f"{split}_std.npy", mmap_mode="r")[valid],
                     np.float32)
    patch_std = std.mean(axis=(1, 2, 3))
    fid = (emb_b * emb_d).sum(1)          # cosine: both L2-normalised
    if split == "validation":
        thr = float(np.percentile(fid, 25))
        src = "p25 of validation fidelity (this run; in-sample)"
    else:
        p = RESULTS_DIR / "zeroshot_validation.json"
        if p.exists():
            thr = float(json.loads(p.read_text())["exploratory"]
                        ["route1_std_vs_low_fidelity"]["fidelity_bottom_quartile_threshold"])
            src = "results/zeroshot_validation.json"
        else:  # recompute from the validation embeddings (identical by construction)
            vmeta = load_split_meta()["validation"]
            vvalid = vmeta["valid"].to_numpy(dtype=bool)
            eb = l2n(np.load(CLIP_DIR / "validation_translated.npy")[vvalid])
            eo = l2n(np.load(CLIP_DIR / "validation_optical.npy")[vvalid])
            thr = float(np.percentile((eb * eo).sum(1), 25))
            src = "recomputed from clip_l14 validation embeddings"
        log(f"    fidelity quartile threshold from validation = {thr:.6f} ({src})")
    fail = fid < thr
    return {
        "question": "does route-1 per-patch mean std flag the bottom quartile of semantic fidelity?",
        "score": "per-patch mean of the ensemble std (translations/{split}_std.npy)",
        "fidelity": "cosine(CLIP translation (b), CLIP optical (d)) per patch",
        "fidelity_bottom_quartile_threshold": thr,
        "threshold_source": src,
        "n_fail": int(fail.sum()),
        "n": int(len(fail)),
        "auroc": float(roc_auc_score(fail, patch_std)),
    }


# -------------------------------------------------------------- hypotheses --

def hypotheses_test(split, labels, ap_by, sims_by, retr_by, log, n_boot=N_BOOT_HYP):
    """PREREG H3 and H4, test only: paired bootstrap over patches (n_boot
    resamples for every CI, retrieval AP included)."""
    out = {}
    h3 = {}
    for nm, xk, yk in (("b_minus_a", "b_clip_translated", "a_clip_sar_raw"),
                       ("d_minus_b", "d_clip_optical", "b_clip_translated")):
        point, ci = paired_diff_ci(ap_by[xk], ap_by[yk], n_boot=n_boot)
        h3[nm] = {"point": point, "ci95": ci, "ci_excludes_0_above": bool(ci[0] > 0)}
        log(f"    H3 {nm}: {point:+.4f} CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    h3["rule"] = ("PREREG H3: (a) < (b) < (d) on sample-wise mAP; supported only "
                  "if both paired bootstrap CIs exclude 0 in that direction")
    h3["supported"] = bool(h3["b_minus_a"]["ci_excludes_0_above"]
                           and h3["d_minus_b"]["ci_excludes_0_above"])
    out["h3"] = h3

    h4 = {"available": "c_route2_ensemble" in ap_by}
    if h4["available"]:
        point, ci = paired_diff_ci(ap_by["c_route2_ensemble"], ap_by["b_clip_translated"],
                                   n_boot=n_boot)
        h4["map_c_minus_b"] = {"point": point, "ci95": ci,
                               "ci_excludes_0_above": bool(ci[0] > 0)}
        log(f"    H4 mAP (c)-(b): {point:+.4f} CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]")
        # retrieval AP: recompute both macro APs on the same resampled patches
        rng = np.random.RandomState(BOOT_SEED)
        n = len(labels)
        diffs = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.randint(0, n, n)
            lab = labels[idx]
            diffs[b] = (class_ap_fast(lab, sims_by["c_route2_ensemble"][idx])
                        - class_ap_fast(lab, sims_by["b_clip_translated"][idx]))
        ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        point = float(retr_by["c_route2_ensemble"] - retr_by["b_clip_translated"])
        h4["retrieval_ap_c_minus_b"] = {"point": point, "ci95": ci,
                                        "ci_excludes_0_above": bool(ci[0] > 0)}
        log(f"    H4 retrieval AP (c)-(b): {point:+.4f} CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]")
        m_ok = h4["map_c_minus_b"]["ci_excludes_0_above"]
        r_ok = h4["retrieval_ap_c_minus_b"]["ci_excludes_0_above"]
        h4["supported"] = bool(m_ok and r_ok)
        h4["partially_supported"] = bool(m_ok != r_ok)
        h4["rule"] = ("PREREG H4: (c) > (b) on sample-wise mAP and class-wise "
                      "retrieval AP; supported if both CIs exclude 0 in that "
                      "direction; partially supported if only one does")
    else:
        h4["note"] = "route 2 embeddings unavailable; H4 not testable"
        h4["supported"] = None
        h4["rule"] = ("PREREG H4: (c) > (b) on sample-wise mAP and class-wise "
                      "retrieval AP; supported if both CIs exclude 0 in that "
                      "direction; partially supported if only one does")
    out["h4"] = h4
    return out


# ----------------------------------------------------------------- figures --

PRIMARY_COLORS = {"a_clip_sar_raw": "#8c8c8c", "b_clip_translated": "tab:blue",
                  "c_route2_ensemble": "tab:orange", "d_clip_optical": "tab:green"}


def bars_fig(order, disp, metrics, base, split, path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    xs = np.arange(len(order))
    for ax, mkey, cikey, title in (
            (axes[0], "map", "map_ci95", "sample-wise mAP (LRAP)"),
            (axes[1], "retrieval_ap_macro", "retrieval_ap_ci95",
             "class-wise retrieval AP (macro)")):
        vals = [metrics[k][mkey] for k in order]
        los = [metrics[k][cikey][0] for k in order]
        his = [metrics[k][cikey][1] for k in order]
        colors = [PRIMARY_COLORS.get(k, "#aec6e8") for k in order]
        ax.bar(xs, vals, color=colors, edgecolor="k", linewidth=0.4)
        ax.errorbar(xs, vals, yerr=[np.array(vals) - np.array(los),
                                    np.array(his) - np.array(vals)],
                    fmt="none", ecolor="k", elinewidth=0.8, capsize=2.5)
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels([disp[k] for k in order], rotation=45, ha="right",
                           fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(bottom=0)
    axes[0].axhline(base["random_label_ranking"], ls=":", c="red",
                    label=f"random ranking ({base['random_label_ranking']:.3f})")
    axes[0].axhline(base["train_label_frequency_prior"], ls="--", c="purple",
                    label=f"train prior ({base['train_label_frequency_prior']:.3f})")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].axhline(base["retrieval_chance_prevalence"], ls=":", c="red",
                    label=f"chance = prevalence ({base['retrieval_chance_prevalence']:.3f})")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"zero-shot on {split} (valid patches; bars = mean, "
                 f"error bars = bootstrap CI over patches, {N_BOOT_CI:,} "
                 f"resamples, seed 0)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def heatmap_fig(order, disp, per_class_by, classes, split, path):
    data = np.full((len(order), len(classes)), np.nan)
    for r, k in enumerate(order):
        for c, cls in enumerate(classes):
            v = per_class_by[k].get(cls)
            if v is not None:
                data[r, c] = v
    fig, ax = plt.subplots(figsize=(14, 0.55 * len(order) + 2.4))
    im = ax.imshow(data, aspect="auto", cmap="viridis", vmin=0.0)
    short = [c[:20] + "…" if len(c) > 20 else c for c in classes]
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(short, rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([disp[k] for k in order], fontsize=8)
    for r in range(len(order)):
        for c in range(len(classes)):
            if np.isfinite(data[r, c]):
                ax.text(c, r, f"{data[r, c]:.2f}", ha="center", va="center",
                        fontsize=5.5,
                        color="white" if data[r, c] < 0.55 * np.nanmax(data) else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="class-wise retrieval AP")
    ax.set_title(f"per-class retrieval AP, {split} (valid patches)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def season_fig(season_rows, disp, split, path):
    inputs = list(dict.fromkeys(r["input"] for r in season_rows))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, mkey, title in ((axes[0], "map", "sample-wise mAP"),
                            (axes[1], "retrieval_ap_macro", "retrieval AP (macro)")):
        for key in inputs:
            rows = {r["season"]: r for r in season_rows if r["input"] == key}
            ys = [rows[s][mkey] if s in rows else np.nan for s in SEASONS]
            ax.plot(SEASONS, ys, "o-", label=disp[key],
                    color=PRIMARY_COLORS.get(key, "#aec6e8"))
        ax.set_title(f"{title} by season", fontsize=10)
        ax.set_xlabel("season (acquisition month)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"failure analysis by season, {split} (valid patches)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# -------------------------------------------------------------------- main --

def evaluate_split(split, meta, meta_all, dev, log=print):
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timings = {}
    tried_gs = set()
    if split == "test":
        # H3 and H4 must come from a single, complete test run: refuse to
        # start unless all three route-2 seed embeddings are present (after
        # one attempt to copy them from the bucket).
        fetch_route2_gs(1.0, "20m", split, log, tried_gs)
        missing = [s for s in SEEDS if not route2_file(1.0, "20m", s, split).exists()]
        if missing:
            raise SystemExit(
                f"REFUSING to run on test: route-2 embedding files are missing for "
                f"seed(s) {missing} ({ROUTE2_DIR}/seed*_frac1.0_s1-20m/{split}.npy, "
                f"local copy absent and gs fetch from {ROUTE2_GS} failed). H3 and H4 "
                "must come from a single complete test run; provide route 2 first.")
        log("  route 2: all 3 seed files present")
    n = len(meta)
    valid = meta["valid"].to_numpy(dtype=bool)
    nv = int(valid.sum())
    log(f"\n=== {split}: {n:,} rows, {nv:,} valid ===")

    classes = json.loads((DATA_DIR / "labels.json").read_text())
    labels = np.load(DATA_DIR / split / "labels.npy").astype(np.int64)[valid]
    seasons = meta["season"].to_numpy()[valid]
    countries = meta["country"].to_numpy()[valid]
    text = l2n(np.load(CLIP_DIR / "text.npy"))

    # ---- inputs ----
    embs, sources = OrderedDict(), {}
    for key, fname in (("a_clip_sar_raw", f"{split}_sar_raw.npy"),
                       ("b_clip_translated", f"{split}_translated.npy"),
                       ("d_clip_optical", f"{split}_optical.npy")):
        embs[key] = load_emb(CLIP_DIR / fname, valid)
        sources[key] = str(CLIP_DIR / fname)

    fetch_route2_gs(1.0, "20m", split, log, tried_gs)
    r2 = load_route2_ensemble(split, valid, 1.0, "20m", require_all=True)
    if r2 is None:
        sources["c_route2_ensemble"] = None
        log("  (c) route 2: SKIPPED (embeddings not found locally or in the bucket)")
    else:
        embs["c_route2_ensemble"] = r2[0]
        sources["c_route2_ensemble"] = {"files": [str(route2_file(1.0, "20m", s, split))
                                                  for s in r2[1]],
                                        "seeds": r2[1], "combination": "L2-normalised mean of seeds"}

    # ---- primary metrics ----
    t = time.time()
    sims_by, ap_by, metrics = {}, {}, {}
    for key, emb in embs.items():
        res = eval_input(emb, labels, text, classes)
        sims_by[key] = res["sims"]
        ap_by[key] = res["ap"]
        metrics[key] = res["metrics"]
        log(f"    {key}: mAP {res['metrics']['map']:.4f}  "
            f"retrieval AP {res['metrics']['retrieval_ap_macro']:.4f}  "
            f"R-prec {res['metrics']['r_precision_macro']:.4f}")
    timings["primary_metrics_sec"] = time.time() - t

    # ---- baselines (clip_embed.baselines: 100 perms seed 0, train prior, prevalence) ----
    rand_map, prior_map, chance_ap = baselines(labels, len(classes), meta_all)
    base = {"random_label_ranking": rand_map,
            "train_label_frequency_prior": prior_map,
            "retrieval_chance_prevalence": chance_ap}
    log(f"    baselines: random {rand_map:.4f}  prior {prior_map:.4f}  "
        f"chance retrieval {chance_ap:.4f}")

    # ---- secondary inputs ----
    t = time.time()
    notes = []
    log("  secondary: route-1 members (CLIP-embedding translations) ...")
    for key, emb in embed_route1_members(split, valid, dev, log).items():
        embs[key] = emb
        sources[key] = {"file": str(TRANS_DIR / f"{split}_members.npy"),
                        "member": key.rsplit("seed", 1)[1],
                        "embedding": "clip_embed.Clip on this run"}
        res = eval_input(emb, labels, text, classes)
        sims_by[key] = res["sims"]
        ap_by[key] = res["ap"]
        metrics[key] = res["metrics"]
    timings["secondary_route1_sec"] = time.time() - t

    if "c_route2_ensemble" in embs:
        t = time.time()
        for seed in SEEDS:
            key = f"route2_member_seed{seed}"
            embs[key] = l2n(np.load(route2_file(1.0, "20m", seed, split))[valid])
            sources[key] = str(route2_file(1.0, "20m", seed, split))
            res = eval_input(embs[key], labels, text, classes)
            sims_by[key] = res["sims"]
            ap_by[key] = res["ap"]
            metrics[key] = res["metrics"]
        timings["secondary_route2_members_sec"] = time.time() - t

    t = time.time()
    for frac in (0.5, 0.25):
        key = f"route2_ensemble_frac{frac}"
        if "c_route2_ensemble" not in embs:
            notes.append(f"{key}: skipped (main route-2 embeddings unavailable)")
            continue
        fetch_route2_gs(frac, "20m", split, log, tried_gs)
        r2 = load_route2_ensemble(split, valid, frac, "20m", require_all=False)
        if r2 is None:
            notes.append(f"{key}: skipped (no seed files at "
                         f"{ROUTE2_DIR}/seed*_frac{frac}_s1-20m)")
            continue
        embs[key] = r2[0]
        sources[key] = {"files": [str(route2_file(frac, "20m", s, split)) for s in r2[1]],
                        "seeds": r2[1], "combination": "L2-normalised mean of available seeds"}
        res = eval_input(embs[key], labels, text, classes)
        sims_by[key] = res["sims"]
        ap_by[key] = res["ap"]
        metrics[key] = res["metrics"]
    key = "route2_ensemble_10m"
    if "c_route2_ensemble" not in embs:
        notes.append(f"{key}: skipped (main route-2 embeddings unavailable)")
    else:
        fetch_route2_gs(1.0, "10m", split, log, tried_gs)
        r2 = load_route2_ensemble(split, valid, 1.0, "10m", require_all=False)
        if r2 is None:
            notes.append(f"{key}: skipped (no seed files at {ROUTE2_DIR}/seed*_frac1.0_s1-10m)")
        else:
            embs[key] = r2[0]
            sources[key] = {"files": [str(route2_file(1.0, "10m", s, split)) for s in r2[1]],
                            "seeds": r2[1], "combination": "L2-normalised mean of available seeds"}
            res = eval_input(embs[key], labels, text, classes)
            sims_by[key] = res["sims"]
            ap_by[key] = res["ap"]
            metrics[key] = res["metrics"]
    timings["secondary_route2_ablation_sec"] = time.time() - t

    # ---- per-input descriptive CIs over patches (secondary: 1,000 resamples) ----
    log(f"  bootstrap CIs (per-input, {N_BOOT_CI:,} resamples, seed 0) ...")
    t = time.time()
    for key in metrics:
        metrics[key]["map_ci95"] = boot_ci(ap_by[key], N_BOOT_CI)
        # retrieval CI: macro AP recomputed per resample (class_ap_fast)
        rng = np.random.RandomState(BOOT_SEED)
        nn = nv
        aps = np.empty(N_BOOT_CI)
        for b in range(N_BOOT_CI):
            idx = rng.randint(0, nn, nn)
            aps[b] = class_ap_fast(labels[idx], sims_by[key][idx])
        metrics[key]["retrieval_ap_ci95"] = [float(np.percentile(aps, 2.5)),
                                             float(np.percentile(aps, 97.5))]
    timings["bootstrap_sec"] = time.time() - t

    # ---- failure analysis (b, c, d) ----
    fa_keys = [k for k, _ in PRIMARY if k in sims_by and k in
               ("b_clip_translated", "c_route2_ensemble", "d_clip_optical")]
    season_rows = breakdown_rows(fa_keys, sims_by, labels,
                                  [seasons == s for s in SEASONS], "season", SEASONS)
    alpine_mask = np.isin(countries, ALPINE)
    alpine_rows = breakdown_rows(fa_keys, sims_by, labels,
                                 [alpine_mask, ~alpine_mask], "group",
                                 ["alpine (AT/CH/XK)", "rest"])
    log("  failure analysis (season, alpine) done")

    # ---- exploratory ----
    log("  exploratory: route-1 std vs semantic-fidelity quartile ...")
    expl = exploratory_route1_std(split, valid,
                                  embs["b_clip_translated"], embs["d_clip_optical"], log)
    log(f"    AUROC {expl['auroc']:.4f} "
        f"({expl['n_fail']:,} of {expl['n']:,} patches below the validation quartile)")

    # ---- hypotheses (test only) ----
    hyp = None
    if split == "test":
        log(f"  hypotheses (paired bootstrap, {N_BOOT_HYP:,} resamples, seed 0) ...")
        t = time.time()
        retr_by = {k: metrics[k]["retrieval_ap_macro"] for k in metrics}
        hyp = hypotheses_test(split, labels, ap_by, sims_by, retr_by, log,
                              n_boot=N_BOOT_HYP)
        timings["hypotheses_sec"] = time.time() - t
        log(f"    H3 supported: {hyp['h3']['supported']}")
        if hyp["h4"]["available"]:
            log(f"    H4 supported: {hyp['h4']['supported']} "
                f"(partial: {hyp['h4']['partially_supported']})")

    # ---- figures + CSVs ----
    disp = dict(PRIMARY)
    for k in metrics:
        disp.setdefault(k, {
            "route1_member_seed0": "route 1 member s0", "route1_member_seed1": "route 1 member s1",
            "route1_member_seed2": "route 1 member s2", "route2_member_seed0": "route 2 member s0",
            "route2_member_seed1": "route 2 member s1", "route2_member_seed2": "route 2 member s2",
            "route2_ensemble_frac0.5": "route 2 @50% train", "route2_ensemble_frac0.25": "route 2 @25% train",
            "route2_ensemble_10m": "route 2, 10 m S1"}.get(k, k))
    order = [k for k, _ in PRIMARY if k in metrics] + \
            [k for k in metrics if k not in dict(PRIMARY)]
    bars_fig(order, disp, metrics, base, split,
             RESULTS_DIR / f"zeroshot_{split}_bars.png")
    heatmap_fig(order, disp, {k: metrics[k]["per_class_ap"] for k in order},
                classes, split, RESULTS_DIR / f"zeroshot_{split}_per_class_heatmap.png")
    if season_rows:
        season_fig(season_rows, disp, split,
                   RESULTS_DIR / f"zeroshot_{split}_season.png")

    import pandas as pd
    rows = [{"input": k, "display": disp[k],
             "group": "primary" if k in dict(PRIMARY) else "secondary",
             "source": json.dumps(sources[k]) if isinstance(sources[k], dict) else sources[k],
             "map": metrics[k]["map"], "map_ci95_lo": metrics[k]["map_ci95"][0],
             "map_ci95_hi": metrics[k]["map_ci95"][1],
             "retrieval_ap_macro": metrics[k]["retrieval_ap_macro"],
             "retrieval_ap_ci95_lo": metrics[k]["retrieval_ap_ci95"][0],
             "retrieval_ap_ci95_hi": metrics[k]["retrieval_ap_ci95"][1],
             "r_precision_macro": metrics[k]["r_precision_macro"]}
            for k in order]
    csv_paths = {
        "inputs": RESULTS_DIR / f"zeroshot_{split}_inputs.csv",
        "per_class_ap": RESULTS_DIR / f"zeroshot_{split}_per_class_ap.csv",
        "season": RESULTS_DIR / f"zeroshot_{split}_season.csv",
        "alpine": RESULTS_DIR / f"zeroshot_{split}_alpine.csv",
    }
    pd.DataFrame(rows).to_csv(csv_paths["inputs"], index=False)
    pd.DataFrame([{"input": k, **{c: metrics[k]["per_class_ap"].get(c) for c in classes}}
                  for k in order]).to_csv(csv_paths["per_class_ap"], index=False)
    pd.DataFrame(season_rows).to_csv(csv_paths["season"], index=False)
    pd.DataFrame(alpine_rows).to_csv(csv_paths["alpine"], index=False)

    # ---- JSON ----
    inputs_json = OrderedDict()
    for k in order:
        inputs_json[k] = {
            "group": "primary" if k in dict(PRIMARY) else "secondary",
            "source": sources[k],
            "n": nv,
            "map": metrics[k]["map"], "map_ci95": metrics[k]["map_ci95"],
            "retrieval_ap_macro": metrics[k]["retrieval_ap_macro"],
            "retrieval_ap_ci95": metrics[k]["retrieval_ap_ci95"],
            "r_precision_macro": metrics[k]["r_precision_macro"],
            "per_class_ap": metrics[k]["per_class_ap"],
        }
    if sources.get("c_route2_ensemble") is None:
        inputs_json["c_route2_ensemble"] = {
            "group": "primary",
            "skipped": (f"route-2 embeddings not found: no "
                        f"{ROUTE2_DIR}/seed{{0,1,2}}_frac1.0_s1-20m/{split}.npy locally "
                        f"and gs copy from {ROUTE2_GS} failed (bucket has no such objects)"),
        }

    result = {
        "script": "eval_zeroshot.py",
        "split": split,
        "prereg": "PREREG.md (H3, H4; secondary and exploratory)",
        "n_patches": n,
        "n_valid": nv,
        "embedding_handling": "float32, re-L2-normalised after loading (text included)",
        "inputs": inputs_json,
        "baselines": {**base,
                      "notes": {"random_label_ranking": "100 permutations, RandomState(0)",
                                "train_label_frequency_prior": "same ranking for every patch, ordered by valid-train label frequency",
                                "retrieval_chance_prevalence": "AP of a random image ranking = class prevalence, macro over classes present"}},
        "hypotheses": hyp if hyp is not None else {
            "note": "PREREG H3/H4 are evaluated on test only (paired bootstrap, "
                    "10,000 resamples, seed 0); run `--splits test`"},
        "failure_analysis": {
            "inputs": fa_keys,
            "season": season_rows,
            "alpine": {"countries": list(ALPINE), "rows": alpine_rows},
        },
        "exploratory": {"route1_std_vs_low_fidelity": expl},
        "secondary_notes": notes,
        "bootstrap": {"hypothesis_ci_resamples": N_BOOT_HYP,
                      "per_input_ci_resamples": N_BOOT_CI,
                      "seed": BOOT_SEED, "unit": "patches (valid rows of the split)",
                      "note": "hypothesis CIs (test only) use the paired "
                              f"{N_BOOT_HYP:,}-resample bootstrap; per-input CIs in "
                              f"'inputs' and the bar chart use {N_BOOT_CI:,}"},
        "figures": {"bars": str(RESULTS_DIR / f"zeroshot_{split}_bars.png"),
                    "per_class_heatmap": str(RESULTS_DIR / f"zeroshot_{split}_per_class_heatmap.png"),
                    "season": str(RESULTS_DIR / f"zeroshot_{split}_season.png") if season_rows else None},
        "csv": {k: str(v) for k, v in csv_paths.items()},
        "runtime_sec": {},
    }
    timings["total_sec"] = time.time() - t0
    result["runtime_sec"] = {k: float(v) for k, v in timings.items()}
    out_json = RESULTS_DIR / f"zeroshot_{split}.json"
    out_json.write_text(json.dumps(result, indent=2, allow_nan=False, default=str) + "\n")
    log(f"  wrote {out_json} (total {timings['total_sec']:.1f}s)")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["validation"],
                        choices=["validation", "test"],
                        help="default: validation only (PREREG: test is used once)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (route-1 member CLIP embedding).")
    dev = torch.device("cuda")

    meta_all = load_split_meta()
    t_start = time.time()
    for split in args.splits:
        evaluate_split(split, meta_all[split], meta_all, dev)
    print(f"\nAll done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
