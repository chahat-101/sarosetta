#!/usr/bin/env python3
"""EXPLORATORY checks on the route-2 encoder. Everything in here is
exploratory (labelled so in the JSON and on stdout); none of it is part of
the PREREG hypothesis tests.

Per split (validation and test, valid patches only, every embedding loaded
as float32 and re-L2-normalised, text included):

  reference   sample-wise mAP and class-wise retrieval AP for (b) CLIP
              translation, (c) route 2, (d) CLIP optical, for context.
  constant    every patch gets the normalised mean of
              clip_l14/train_optical.npy as its embedding.
  spread      for (b), (c), (d): the mean pairwise cosine between the
              input's own embeddings on 5,000 valid patches (seed 0), and
              the mean cosine to the train-optical centroid (all valid
              patches). A degenerate "everything close to the mean" model
              would have pairwise cosine ~1.
  agreement   mean per-patch cosine(c, d), next to cosine(b, d): how close
              the student (and the translation) sit to the teacher.
  shrinkage  score normalise(d + lambda * centroid) for lambda in
              {0, 0.25, 0.5, 1, 2}: how much merely pulling the optical
              embeddings toward the train mean raises the scores, i.e. how
              much of (c)'s advantage over (d) could be plain shrinkage.
  per class   the 5 largest and 5 smallest AP(c) - AP(d) over classes
              present (both splits in the JSON; the printed footer shows
              test).

Writes results/check_route2.json and prints one summary table.
"""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, label_ranking_average_precision_score

from clip_embed import DATA_DIR, OUT_DIR as CLIP_DIR, load_split_meta
from eval_translation import per_patch_ap
from eval_zeroshot import (ROUTE2_DIR, SEEDS as R2_SEEDS, class_ap_fast, l2n)

REPO = Path(__file__).resolve().parent
RESULTS_DIR = REPO / "results"
SPLITS = ("validation", "test")
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0)
SPREAD_N = 5_000
SPREAD_SEED = 0
DISPLAY = {"b_clip_translated": "CLIP translation (b)",
           "c_route2_ensemble": "route 2 ensemble (c)",
           "d_clip_optical": "CLIP optical (d)"}


def load_inputs(split, valid):
    b = l2n(np.load(CLIP_DIR / f"{split}_translated.npy")[valid])
    d = l2n(np.load(CLIP_DIR / f"{split}_optical.npy")[valid])
    embs = [l2n(np.load(ROUTE2_DIR / f"seed{s}_frac1.0_s1-20m" / f"{split}.npy")[valid])
            for s in R2_SEEDS]
    c = l2n(np.mean(embs, axis=0))
    return {"b_clip_translated": b, "c_route2_ensemble": c, "d_clip_optical": d}


def score(emb, labels, text):
    """(sample-wise mAP, macro class-wise retrieval AP) of an (N, 768) input."""
    sims = emb @ text.T
    return (float(label_ranking_average_precision_score(labels, sims)),
            class_ap_fast(labels, sims))


def per_class_diff(embs, labels, text, classes):
    """AP(c) - AP(d) per class present, sorted from largest to smallest."""
    sims_c = embs["c_route2_ensemble"] @ text.T
    sims_d = embs["d_clip_optical"] @ text.T
    rows = []
    for c in np.flatnonzero(labels.sum(axis=0) > 0):
        ap_c = float(average_precision_score(labels[:, c], sims_c[:, c]))
        ap_d = float(average_precision_score(labels[:, c], sims_d[:, c]))
        rows.append({"class": classes[c], "ap_c": ap_c, "ap_d": ap_d,
                     "diff": ap_c - ap_d})
    rows.sort(key=lambda r: -r["diff"])
    return rows


def main():
    t0 = time.time()
    meta_all = load_split_meta()
    classes = json.loads((DATA_DIR / "labels.json").read_text())
    text = l2n(np.load(CLIP_DIR / "text.npy"))

    # train-optical centroid: re-normalise rows, mean, normalise the mean
    train_opt = l2n(np.load(CLIP_DIR / "train_optical.npy"))
    centroid = l2n(train_opt.mean(axis=0, keepdims=True))[0]

    out = {
        "exploratory": True,
        "note": ("EXPLORATORY sanity checks on the route-2 encoder; "
                 "not part of the PREREG hypothesis tests"),
        "setup": {
            "splits": list(SPLITS),
            "valid_patches_only": True,
            "embedding_handling": "float32, re-L2-normalised after loading (text included)",
            "centroid": ("L2-normalised mean of re-normalised rows of "
                         "clip_l14/train_optical.npy (all rows)"),
            "route2_ensemble": "L2-normalised mean of seeds 0, 1, 2 (frac1.0_s1-20m)",
            "spread_sample": {"n": SPREAD_N, "seed": SPREAD_SEED,
                               "note": "pairwise cosine on the sample; "
                                       "cosine-to-centroid over all valid patches"},
            "lambdas": list(LAMBDAS),
        },
        "splits": {},
    }

    table = []  # (split, item, map, retr, cos_centroid, pair_cos, cos_to_d)
    for split in SPLITS:
        meta = meta_all[split]
        valid = meta["valid"].to_numpy(dtype=bool)
        nv = int(valid.sum())
        labels = np.load(DATA_DIR / split / "labels.npy").astype(np.int64)[valid]
        embs = load_inputs(split, valid)

        ref = {k: score(v, labels, text) for k, v in embs.items()}

        # constant baseline: every patch gets the centroid
        const = np.tile(centroid, (nv, 1))
        const_map, const_retr = score(const, labels, text)
        assert np.isclose(per_patch_ap(labels, const @ text.T).mean(),
                         const_map, atol=1e-9), "tie handling broken"

        # spread
        rng = np.random.RandomState(SPREAD_SEED)
        sel = rng.choice(nv, size=SPREAD_N, replace=False)
        spread = {}
        for k, v in embs.items():
            gram = v[sel] @ v[sel].T                      # rows are unit norm
            pair = (gram.sum() - SPREAD_N) / (SPREAD_N * (SPREAD_N - 1))
            spread[k] = {"mean_pairwise_cos": float(pair),
                         "mean_cos_to_train_centroid": float((v @ centroid).mean())}

        # student-teacher agreement
        agree = {
            "cos_c_d_mean": float((embs["c_route2_ensemble"]
                                   * embs["d_clip_optical"]).sum(1).mean()),
            "cos_b_d_mean": float((embs["b_clip_translated"]
                                   * embs["d_clip_optical"]).sum(1).mean()),
        }

        # shrinkage of the teacher toward the centroid
        shrink = {}
        for lam in LAMBDAS:
            m, r = score(l2n(embs["d_clip_optical"] + lam * centroid), labels, text)
            shrink[f"{lam:g}"] = {"map": m, "retrieval_ap_macro": r}

        pcd = per_class_diff(embs, labels, text, classes)

        out["splits"][split] = {
            "n_valid": nv,
            "reference": {k: {"map": v[0], "retrieval_ap_macro": v[1]}
                          for k, v in ref.items()},
            "constant_baseline": {"map": const_map, "retrieval_ap_macro": const_retr},
            "spread": spread,
            "student_teacher_agreement": agree,
            "shrinkage_d_plus_lambda_centroid": shrink,
            "per_class_ap_c_minus_d": {
                "largest": pcd[:5],
                "smallest": list(reversed(pcd[-5:])),
                "all": pcd,
            },
        }

        cos_d = {"b_clip_translated": agree["cos_b_d_mean"],
                 "c_route2_ensemble": agree["cos_c_d_mean"],
                 "d_clip_optical": None}
        for k in ("b_clip_translated", "c_route2_ensemble", "d_clip_optical"):
            table.append((split, DISPLAY[k], ref[k][0], ref[k][1],
                          spread[k]["mean_cos_to_train_centroid"],
                          spread[k]["mean_pairwise_cos"], cos_d[k]))
        table.append((split, "constant: train centroid", const_map, const_retr,
                      None, None, None))
        for lam in LAMBDAS:
            table.append((split, f"d + {lam:g} x centroid",
                          shrink[f"{lam:g}"]["map"],
                          shrink[f"{lam:g}"]["retrieval_ap_macro"],
                          None, None, None))

    out["runtime_sec"] = float(time.time() - t0)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "check_route2.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False, default=str) + "\n")

    # ---- one summary table ----
    def fmt(v, nd=4):
        return "" if v is None else f"{v:.{nd}f}"

    print("EXPLORATORY (not part of the PREREG hypothesis tests) -- check_route2")
    print(f"centroid = normalised mean of train_optical.npy "
          f"({train_opt.shape[0]:,} rows); valid patches only; embeddings re-normalised")
    hdr = f"{'split':<12}{'item':<26}{'mAP':>8}{'retrAP':>9}{'cos->cent':>11}" \
          f"{'pair cos':>10}{'cos->d':>9}"
    print(hdr)
    print("-" * len(hdr))
    for split, item, m, r, cc, pc, cd in table:
        print(f"{split:<12}{item:<26}{fmt(m):>8}{fmt(r):>9}{fmt(cc):>11}"
              f"{fmt(pc):>10}{fmt(cd):>9}")
    print("-" * len(hdr))
    for row in out["splits"]["test"]["per_class_ap_c_minus_d"]["largest"]:
        print(f"  AP(c)-AP(d) largest: {row['class'][:44]:<46s} "
              f"{row['diff']:+.4f}  (c {row['ap_c']:.3f} vs d {row['ap_d']:.3f})")
    for row in out["splits"]["test"]["per_class_ap_c_minus_d"]["smallest"]:
        print(f"  AP(c)-AP(d) smallest: {row['class'][:44]:<46s} "
              f"{row['diff']:+.4f}  (c {row['ap_c']:.3f} vs d {row['ap_d']:.3f})")
    print("(validation per-class extremes and full per-class lists are in the JSON)")
    print(f"wrote {path}  ({out['runtime_sec']:.1f}s)")


if __name__ == "__main__":
    main()
