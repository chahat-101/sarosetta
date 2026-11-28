#!/usr/bin/env python3
"""Diffusion translation evaluation, implementing prereg/addendum_diffusion.md
exactly (H5, H6 and the secondary metrics). All heavy lifting reuses
functions from eval_translation, eval_zeroshot and clip_embed; nothing is
copied. Nothing here touches H1-H4 or their results.

Inputs:
  ~/data/translations/diffusion_{split}_{samples,mean,std,idx}.npy
    samples  (M, 4, 3, 60, 60) float16 in [0, 1], k = 0..3
    mean     (M, 3, 60, 60)    the k-average, clipped to [0, 1]
    std      (M, 3, 60, 60)    per-channel std across samples; it is averaged
                               over RGB here for the uncertainty score, as in H2
    idx      (M,)              row indices within the split's arrays (valid rows)
  validation: the 3,000 RandomState(0) subset, used ONLY to set the H6
  thresholds. test: every valid patch or the 6,000 RandomState(0) subset;
  all H5/H6 comparisons run on these patches, with pix2pix evaluated on
  exactly the same rows (its mean/std come from the eval_translation
  outputs, its CLIP embedding from clip_l14/{split}_translated.npy).
  Targets from ~/data/sarosetta_20m via eval_translation.load_target; the
  optical CLIP embeddings and text from clip_l14; the diffusion mean and
  sample k=0 are CLIP-embedded here with clip_embed.Clip.

H5 (test patches, pix2pix on the same patches, paired bootstrap over
patches, 10,000 resamples, seed 0):
  (a) per-patch LPIPS difference, reported as pix2pix - diffusion
      (positive = diffusion better);
  (b) per-patch sample-wise AP difference, diffusion - pix2pix, using
      CLIP-embedded diffusion means.
  Each part supported if its 95% CI excludes 0 in the predicted direction;
  H5 supported if both, partially if one.

H6:
  (a) each method flags its own wrong pixels. Diffusion tau = p75 of the
      diffusion-mean error over the validation-subset pixels; pix2pix tau =
      H2's tau (results/translation_validation.json). The same 2,000,000
      test pixels, sampled with seed 0 in the same way as H2. Paired patch
      bootstrap of AUROC(diffusion) - AUROC(pix2pix), 1,000 resamples with
      multiplicity weights. Supported if the CI is above 0.
  (b) AUROC of the patch mean of diffusion std for flagging the bottom
      quartile of diffusion semantic fidelity (CLIP cosine of the diffusion
      translation vs real optical), threshold = validation-subset p25.
      1,000-resample CI; supported if the CI lower bound is above 0.5.
  H6 supported if both parts hold, partially if one.

Secondary: single sample k=0 on LPIPS and mAP; PSNR, SSIM, LPIPS, retrieval
AP (+R-precision) of the diffusion mean with 1,000-resample CIs; season
breakdown; the random, prior, constant-centroid and chance baselines on the
same patches.

Output: results/diffusion_test.json. With --dry-run, pix2pix members stand
in for the samples (3 instead of 4) on 500 RandomState(0) patches of each
split, and only /tmp/diffusion_dry_run.json is written - a pipeline test.

usage: python3 eval_diffusion.py [--dry-run]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import lpips
from sklearn.metrics import label_ranking_average_precision_score, roc_auc_score

from clip_embed import BATCH as CLIP_BATCH, DATA_DIR, OUT_DIR as CLIP_DIR, Clip, load_split_meta
from eval_translation import (H2_PIXELS, RESULTS_DIR, TRANS_DIR, boot_mean_ci,
                              get_tau, load_target, lpips_array, per_patch_ap,
                              psnr_array, ssim_array, weighted_auroc)
from eval_zeroshot import (BOOT_SEED, N_BOOT_CI, N_BOOT_HYP, SEASONS, baselines,
                           breakdown_rows, class_ap_fast, l2n, paired_diff_ci,
                           r_precision_macro)

DRY_N = 500
H6_BOOT = 1_000            # H6 CI resamples (addendum: "as in H2")
IM = 60
SPLITS = ("validation", "test")


# ------------------------------------------------------------------ inputs --

def load_diffusion(split):
    """Load the addendum's sampling outputs; returns (samples, mean, std, idx)."""
    base = TRANS_DIR / f"diffusion_{split}"
    missing = [f"{base}_{k}.npy" for k in ("samples", "mean", "std", "idx")
               if not (Path(f"{base}_{k}.npy")).exists()]
    if missing:
        raise SystemExit("diffusion outputs not found: " + ", ".join(str(m) for m in missing)
                         + "\nSample the diffusion model first (addendum 'Sampling'), "
                           "or use --dry-run to test the pipeline.")
    samples = np.load(f"{base}_samples.npy", mmap_mode="r")
    mean = np.load(f"{base}_mean.npy", mmap_mode="r")
    std = np.load(f"{base}_std.npy", mmap_mode="r")
    idx = np.load(f"{base}_idx.npy")
    return samples, mean, std, idx


def dry_run_diffusion(split, valid):
    """Pix2pix members as stand-in 'samples' (3 instead of 4) on DRY_N
    RandomState(0) valid patches - pipeline test only."""
    rng = np.random.RandomState(0)
    rows = rng.choice(np.flatnonzero(valid), size=DRY_N, replace=False)
    members = np.load(TRANS_DIR / f"{split}_members.npy", mmap_mode="r")[rows]
    samples = np.asarray(members, np.float32)          # (n, 3, 3, 60, 60)
    return samples, samples.mean(axis=1), samples.std(axis=1), rows


def check_subset(split, meta, idx, expect_valid=True):
    n = len(meta)
    assert idx.ndim == 1 and np.issubdtype(idx.dtype, np.integer)
    assert len(np.unique(idx)) == len(idx), f"{split}: duplicate idx rows"
    assert idx.min() >= 0 and idx.max() < n
    if expect_valid:
        assert meta["valid"].to_numpy(dtype=bool)[idx].all(), \
            f"{split}: diffusion idx contains invalid rows"


def clip_embed_images(arr, clip, n):
    """Embed (N, 3, 60, 60) float32 [0, 1] images with clip_embed's Clip."""
    def gen():
        for i in range(0, n, CLIP_BATCH):
            yield torch.from_numpy(np.ascontiguousarray(arr[i:i + CLIP_BATCH]))
    return clip.encode(gen(), n)


# --------------------------------------------------------------- H6 pieces --

def h6a(d_std, d_err, tau_d, p_std, p_err, tau_p, log=print):
    """Each method flags its own wrong pixels on the same 2M seed-0 pixel
    sample (same sampling as H2); paired patch bootstrap of the AUROC
    difference, 1,000 resamples with multiplicity weights."""
    m, h, w = d_std.shape
    pool = m * h * w
    n_pix = min(H2_PIXELS, pool)
    rng = np.random.RandomState(0)               # as in H2
    sel = rng.choice(pool, size=n_pix, replace=False)
    pid = (sel // (h * w)).astype(np.int64)
    d_wrong = d_err.reshape(-1)[sel] > tau_d
    p_wrong = p_err.reshape(-1)[sel] > tau_p
    d_score = d_std.reshape(-1)[sel]
    p_score = p_std.reshape(-1)[sel]
    auroc_d = float(roc_auc_score(d_wrong, d_score))
    auroc_p = float(roc_auc_score(p_wrong, p_score))

    def prep(score, wrong):
        order = np.argsort(score, kind="stable")
        s = score[order]
        y = wrong[order].astype(np.float64)
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        return y, starts, pid[order]

    yd, sd_st, pid_d = prep(d_score, d_wrong)
    yp, sp_st, pid_p = prep(p_score, p_wrong)
    rng_b = np.random.RandomState(0)             # as in H2
    diffs = np.empty(H6_BOOT)
    for b in range(H6_BOOT):
        mult = np.bincount(rng_b.randint(0, m, size=m), minlength=m).astype(np.float64)
        diffs[b] = (weighted_auroc(yd, sd_st, mult[pid_d])
                    - weighted_auroc(yp, sp_st, mult[pid_p]))
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    log(f"    H6a: AUROC diffusion {auroc_d:.4f}  pix2pix {auroc_p:.4f}  "
         f"diff CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    return {
        "tau_diffusion_validation_p75": float(tau_d),
        "tau_pix2pix_h2": float(tau_p),
        "n_pixels_sampled": int(n_pix),
        "pixel_pool": int(pool),
        "auroc_diffusion": auroc_d,
        "auroc_pix2pix_same_pixels": auroc_p,
        "auroc_diff_ci95": ci,
        "supported": bool(ci[0] > 0),
    }


def h6b(patch_std, fid, thr, log=print):
    """AUROC of the patch-mean diffusion std for the bottom fidelity quartile
    (threshold from the validation subset); 1,000-resample bootstrap CI."""
    fail = fid < thr
    auroc = float(roc_auc_score(fail, patch_std))
    n = len(fail)
    rng = np.random.RandomState(BOOT_SEED)
    aucs = np.empty(H6_BOOT)
    for b in range(H6_BOOT):
        idx = rng.randint(0, n, n)
        aucs[b] = roc_auc_score(fail[idx], patch_std[idx])
    ci = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    log(f"    H6b: AUROC {auroc:.4f}  CI95 [{ci[0]:.4f}, {ci[1]:.4f}]  "
        f"({int(fail.sum())} of {n} below the validation quartile)")
    return {
        "fidelity_bottom_quartile_threshold": float(thr),
        "n_fail": int(fail.sum()),
        "n": int(n),
        "auroc": auroc,
        "auroc_ci95": ci,
        "supported": bool(ci[0] > 0.5),
    }


# -------------------------------------------------------------------- main --

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="pipeline test: pix2pix members as stand-in samples "
                             f"(3 instead of 4) on {DRY_N} RandomState(0) patches per "
                             "split; writes /tmp/diffusion_dry_run.json only")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (CLIP embedding + LPIPS).")
    dev = torch.device("cuda")
    t0 = time.time()
    timings = {}

    meta_all = load_split_meta()
    classes = json.loads((DATA_DIR / "labels.json").read_text())
    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())
    text = l2n(np.load(CLIP_DIR / "text.npy"))

    data = {}
    for split in SPLITS:
        if args.dry_run:
            samples, mean, std, idx = dry_run_diffusion(
                split, meta_all[split]["valid"].to_numpy(dtype=bool))
        else:
            samples, mean, std, idx = load_diffusion(split)
        check_subset(split, meta_all[split], idx)
        data[split] = {"samples": samples, "mean": np.asarray(mean, np.float32),
                      "std": np.asarray(std, np.float32), "idx": idx}
        print(f"{split}: {len(idx):,} patches, {samples.shape[1]} samples"
              + (" [DRY RUN: pix2pix members as stand-in samples]"
                 if args.dry_run else ""))

    # ---- H6 thresholds from the validation subset (used for nothing else) ----
    t = time.time()
    dv = data["validation"]
    tgt_val = load_target("validation", stats)[dv["idx"]]
    err_val = np.abs(dv["mean"] - tgt_val).mean(axis=1)          # (M, 60, 60)
    tau_diff = float(np.percentile(err_val, 75))
    clip = Clip()
    emb_d_val = l2n(clip_embed_images(dv["mean"], clip, len(dv["idx"])))
    emb_o_val = l2n(np.load(CLIP_DIR / "validation_optical.npy")[dv["idx"]])
    fid_val = (emb_d_val * emb_o_val).sum(1)
    thr_fid = float(np.percentile(fid_val, 25))
    timings["validation_thresholds_sec"] = time.time() - t
    print(f"validation subset: tau_diffusion = {tau_diff:.6f}  "
          f"fidelity p25 = {thr_fid:.6f}")

    # ---- test subset ----
    dt = data["test"]
    idx = dt["idx"]
    m = len(idx)
    meta_test = meta_all["test"]
    valid = meta_test["valid"].to_numpy(dtype=bool)
    labels_sub = np.load(DATA_DIR / "test" / "labels.npy").astype(np.int64)[idx]
    seasons_sub = meta_test["season"].to_numpy()[idx]
    tgt = load_target("test", stats)[idx]
    diff_mean = dt["mean"]                                    # (M, 3, 60, 60) f32
    diff_err = np.abs(diff_mean - tgt).mean(axis=1)           # (M, 60, 60)
    diff_std_rgb = dt["std"].mean(axis=1)                     # RGB-averaged score
    k0 = np.asarray(dt["samples"][:, 0], np.float32)          # single sample

    # pix2pix on exactly the same patches
    p2p_mean = np.load(TRANS_DIR / "test_mean.npy", mmap_mode="r")[idx]
    p2p_mean = np.asarray(p2p_mean, np.float32)
    p2p_err = np.abs(p2p_mean - tgt).mean(axis=1)
    p2p_std_rgb = np.asarray(
        np.load(TRANS_DIR / "test_std.npy", mmap_mode="r")[idx], np.float32).mean(axis=1)

    # ---- pixel metrics ----
    t = time.time()
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    lps_diff = lpips_array(lp, diff_mean, tgt, dev)
    lps_k0 = lpips_array(lp, k0, tgt, dev)
    lps_p2p = lpips_array(lp, p2p_mean, tgt, dev)
    psnr_diff = psnr_array(diff_mean, tgt)
    ssim_diff = ssim_array(diff_mean, tgt)
    del lp
    torch.cuda.empty_cache()
    timings["pixel_metrics_sec"] = time.time() - t

    # ---- CLIP embeddings (diffusion mean, sample k=0) ----
    t = time.time()
    emb_d = l2n(clip_embed_images(diff_mean, clip, m))
    emb_k0 = l2n(clip_embed_images(k0, clip, m))
    del clip
    torch.cuda.empty_cache()
    if not args.dry_run:
        np.save(CLIP_DIR / "test_diffusion_mean.npy", emb_d.astype(np.float16))
    emb_p2p = l2n(np.load(CLIP_DIR / "test_translated.npy")[idx])
    emb_opt = l2n(np.load(CLIP_DIR / "test_optical.npy")[idx])
    timings["clip_sec"] = time.time() - t

    sims_d, sims_k0, sims_p2p = emb_d @ text.T, emb_k0 @ text.T, emb_p2p @ text.T
    ap_d = per_patch_ap(labels_sub, sims_d)
    ap_k0 = per_patch_ap(labels_sub, sims_k0)
    ap_p2p = per_patch_ap(labels_sub, sims_p2p)
    map_d = float(label_ranking_average_precision_score(labels_sub, sims_d))
    map_k0 = float(label_ranking_average_precision_score(labels_sub, sims_k0))
    map_p2p = float(label_ranking_average_precision_score(labels_sub, sims_p2p))
    for a, mm in ((ap_d, map_d), (ap_k0, map_k0), (ap_p2p, map_p2p)):
        assert np.isclose(a.mean(), mm, atol=1e-9)
    retr_d = class_ap_fast(labels_sub, sims_d)
    fid_d = (emb_d * emb_opt).sum(1)

    # ---- H5 ----
    print("H5 (paired bootstrap, 10,000 resamples, seed 0) ...")
    t = time.time()
    lp_point, lp_ci = paired_diff_ci(lps_p2p, lps_diff, n_boot=N_BOOT_HYP)
    map_point, map_ci = paired_diff_ci(ap_d, ap_p2p, n_boot=N_BOOT_HYP)
    timings["h5_sec"] = time.time() - t
    print(f"    H5 LPIPS pix2pix - diffusion: {lp_point:+.4f} "
          f"CI95 [{lp_ci[0]:+.4f}, {lp_ci[1]:+.4f}]")
    print(f"    H5 mAP  diffusion - pix2pix: {map_point:+.4f} "
          f"CI95 [{map_ci[0]:+.4f}, {map_ci[1]:+.4f}]")
    lp_ok, map_ok = lp_ci[0] > 0, map_ci[0] > 0
    h5 = {
        "rule": ("addendum H5: diffusion beats the pix2pix ensemble mean on (a) LPIPS "
                 "(lower) and (b) CLIP zero-shot sample-wise mAP (higher) on the same "
                 "test patches; each part supported if its paired-bootstrap CI "
                 "(10,000 resamples, seed 0) excludes 0 in the predicted direction"),
        "lpips_pix2pix_minus_diffusion": {"point": lp_point, "ci95": lp_ci,
                                          "ci_excludes_0_above": bool(lp_ok)},
        "map_diffusion_minus_pix2pix": {"point": map_point, "ci95": map_ci,
                                        "ci_excludes_0_above": bool(map_ok)},
        "supported": bool(lp_ok and map_ok),
        "partially_supported": bool(lp_ok != map_ok),
    }

    # ---- H6 ----
    print("H6 ...")
    t = time.time()
    h6a_out = h6a(diff_std_rgb, diff_err, tau_diff, p2p_std_rgb, p2p_err,
                  get_tau("test"))
    h6b_out = h6b(diff_std_rgb.mean(axis=(1, 2)), fid_d, thr_fid)
    timings["h6_sec"] = time.time() - t
    h6 = {
        "a_own_wrong_pixels": h6a_out,
        "b_patch_std_vs_low_fidelity": h6b_out,
        "rule": ("addendum H6: (a) each method flags its own wrong pixels, AUROC "
                 "difference (diffusion - pix2pix) supported if its paired patch "
                 "bootstrap CI (1,000 resamples) is above 0; (b) patch-mean diffusion "
                 "std flags the bottom fidelity quartile, supported if the CI lower "
                 "bound is above 0.5; H6 supported if both hold, partially if one"),
        "supported": bool(h6a_out["supported"] and h6b_out["supported"]),
        "partially_supported": bool(h6a_out["supported"] != h6b_out["supported"]),
    }

    # ---- secondary ----
    print("secondary ...")
    t = time.time()
    rng = np.random.RandomState(BOOT_SEED)
    retr_boots = np.empty(N_BOOT_CI)
    for b in range(N_BOOT_CI):
        ii = rng.randint(0, m, m)
        retr_boots[b] = class_ap_fast(labels_sub[ii], sims_d[ii])
    retr_ci = [float(np.percentile(retr_boots, 2.5)),
               float(np.percentile(retr_boots, 97.5))]

    season_rows = breakdown_rows(["diffusion_mean"], {"diffusion_mean": sims_d},
                                 labels_sub, [seasons_sub == s for s in SEASONS],
                                 "season", SEASONS)

    rand_map, prior_map, chance_ap = baselines(labels_sub, len(classes), meta_all)
    train_opt = l2n(np.load(CLIP_DIR / "train_optical.npy"))
    centroid = l2n(train_opt.mean(axis=0, keepdims=True))[0]
    const_sims = np.tile(centroid, (m, 1)) @ text.T
    const_map = float(label_ranking_average_precision_score(labels_sub, const_sims))
    const_retr = class_ap_fast(labels_sub, const_sims)
    timings["secondary_sec"] = time.time() - t

    secondary = {
        "diffusion_mean": {
            "psnr": {"mean": float(psnr_diff.mean()), "ci95": boot_mean_ci(psnr_diff, N_BOOT_CI)},
            "ssim": {"mean": float(ssim_diff.mean()), "ci95": boot_mean_ci(ssim_diff, N_BOOT_CI)},
            "lpips": {"mean": float(lps_diff.mean()), "ci95": boot_mean_ci(lps_diff, N_BOOT_CI)},
            "map": {"mean": map_d, "ci95": boot_mean_ci(ap_d, N_BOOT_CI)},
            "retrieval_ap_macro": {"mean": retr_d, "ci95": retr_ci},
            "r_precision_macro": r_precision_macro(labels_sub, sims_d),
            "semantic_fidelity_mean": float(fid_d.mean()),
        },
        "diffusion_sample_k0": {
            "lpips": {"mean": float(lps_k0.mean()), "ci95": boot_mean_ci(lps_k0, N_BOOT_CI)},
            "map": {"mean": map_k0, "ci95": boot_mean_ci(ap_k0, N_BOOT_CI)},
        },
        "pix2pix_same_patches": {
            "lpips": {"mean": float(lps_p2p.mean())},
            "map": {"mean": map_p2p},
            "retrieval_ap_macro": class_ap_fast(labels_sub, sims_p2p),
        },
        "season": season_rows,
        "baselines": {
            "random_label_ranking": rand_map,
            "train_label_frequency_prior": prior_map,
            "constant_centroid": {"map": const_map, "retrieval_ap_macro": const_retr},
            "retrieval_chance_prevalence": chance_ap,
        },
    }

    result = {
        "script": "eval_diffusion.py",
        "prereg": "prereg/addendum_diffusion.md (H5, H6, secondary)",
        "dry_run": bool(args.dry_run),
        "inputs": {
            "n_test_patches": int(m),
            "n_validation_patches": int(len(data['validation']['idx'])),
            "n_samples": int(data["test"]["samples"].shape[1]),
            "test_idx": str(TRANS_DIR / "diffusion_test_idx.npy"),
            "std_handling": "per-channel std averaged over RGB (as in H2)",
            "patch_selection": ("dry run: RandomState(0) choice of "
                                f"{DRY_N} valid patches per split"
                                if args.dry_run else
                                "addendum 'Sampling': all valid test patches or the "
                                "6,000 RandomState(0) subset; validation 3,000 subset"),
        },
        "h5": h5,
        "h6": h6,
        "secondary": secondary,
        "runtime_sec": {},
    }
    timings["total_sec"] = time.time() - t0
    result["runtime_sec"] = {k: float(v) for k, v in timings.items()}

    out = Path("/tmp/diffusion_dry_run.json") if args.dry_run \
        else RESULTS_DIR / "diffusion_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False, default=str) + "\n")
    print(f"wrote {out} (total {timings['total_sec']:.1f}s)")
    if args.dry_run:
        print("DRY RUN: stand-in inputs (pix2pix members); numbers are meaningless, "
              "pipeline only. Nothing written under results/.")


if __name__ == "__main__":
    main()
DISPLAY = {"diffusion_mean": "diffusion mean of 4 samples",
           "diffusion_sample_k0": "diffusion sample k=0"}
