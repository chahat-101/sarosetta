#!/usr/bin/env python3
"""Linear probe (H7) per prereg/addendum_2.md. The probe reads the frozen
embeddings with a supervised classifier instead of CLIP's text prompts:
does route 2 still beat translate-then-CLIP?

Inputs (valid rows only, re-L2-normalised in float32 after loading):
  (a) clip_l14/{split}_sar_raw.npy      CLIP on raw SAR
  (b) clip_l14/{split}_translated.npy    CLIP on the pix2pix translation
  (c) the L2-normalised mean of the 3 route-2 seeds
      (~/data/route2/seed{0,1,2}_frac1.0_s1-20m/{split}.npy)
  (d) clip_l14/{split}_optical.npy       CLIP on real optical
  (e) CLIP on the diffusion translation: for validation,
      clip_l14/validation_diffusion.npy (VM 2's full-split file; note that
      clip_l14/validation_diffusion_mean.npy is only the 3,000-patch H6
      subset and is NOT used); for test, clip_l14/test_diffusion_mean.npy
      as saved by eval_diffusion.py - otherwise computed here with
      clip_embed.py's Clip via eval_diffusion.clip_embed_images.
      (e) is skipped with a note while the files are missing.

Probe (addendum): fit on validation, evaluate on test. One-vs-rest logistic
regression over the 19 classes (OneVsRestClassifier over binary
LogisticRegression), L2 penalty, lbfgs, max_iter 2000. Features
standardised with a StandardScaler fitted on the probe data (per-fold
scaling inside the CV to keep it leak-free). C from {0.01, 0.1, 1, 10} by
5-fold cross-validation on the probe data (KFold, shuffle, random_state 0)
maximising macro class-wise AP (mean over folds, macro over classes
present in each held-out fold). One C per input; refit on all probe data.

Metrics on test: macro class-wise AP over classes present (primary),
sample-wise mAP and per-class AP (secondary), label-frequency prior
baseline (same ranking for every patch, ordered by valid-train frequency).

H7: macro AP of the probe on (c) minus (b), paired bootstrap over test
patches, 10,000 resamples, seed 0, macro AP recomputed per resample.
Supported if the 95% CI is above 0. Exploratory: (d)-(c) and (e)-(b).

Outputs: results/probe_test.json. --cv-only runs just the validation
cross-validation (no test data touched) and writes
results/probe_cv_validation.json.

usage: python3 eval_probe.py [--cv-only]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, label_ranking_average_precision_score
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from clip_embed import DATA_DIR, OUT_DIR as CLIP_DIR, Clip, load_split_meta
from eval_translation import RESULTS_DIR, per_patch_ap
from eval_zeroshot import (ROUTE2_DIR, SEEDS as R2_SEEDS, baselines, class_ap_fast,
                            l2n, load_route2_ensemble)

C_GRID = (0.01, 0.1, 1.0, 10.0)
N_FOLDS = 5
CV_SEED = 0
N_BOOT = 10_000                 # H7 paired bootstrap (addendum stats)
BOOT_SEED = 0
DISPLAY = {"a_clip_sar_raw": "CLIP raw SAR (a)", "b_clip_translated": "CLIP translation (b)",
           "c_route2_ensemble": "route 2 ensemble (c)", "d_clip_optical": "CLIP optical (d)",
           "e_diffusion_mean": "CLIP diffusion (e)"}


# ------------------------------------------------------------------ inputs --

def load_diffusion_emb(split, valid, n_split_rows, log=print):
    """(e): validation wants VM 2's full-split file; test wants
    eval_diffusion's saved embeddings, computed here if absent."""
    if split == "validation":
        p = CLIP_DIR / "validation_diffusion.npy"
        if not p.exists():
            return None, (f"skipped: {p} not found (VM 2's full-split diffusion "
                           "embeddings; validation_diffusion_mean.npy is only the "
                           "3,000-patch H6 subset and is not used)")
        emb = np.load(p)
        src = str(p)
    else:
        p = CLIP_DIR / "test_diffusion_mean.npy"
        if p.exists():
            emb, src = np.load(p), str(p)
        else:
            import torch
            from eval_diffusion import clip_embed_images, load_diffusion
            samples, mean_mm, std, idx = load_diffusion(split)
            assert np.array_equal(np.flatnonzero(valid), np.sort(idx)), \
                "diffusion test subset is not the full valid split"
            clip = Clip()
            emb = clip_embed_images(np.asarray(mean_mm, np.float32), clip, len(idx))
            np.save(p, emb.astype(np.float16))
            src = f"computed here with clip_embed.Clip, saved to {p}"
    emb = np.asarray(emb, np.float32)
    if len(emb) == int(valid.sum()):
        return l2n(emb), src
    if len(emb) == n_split_rows:
        return l2n(emb[valid]), src + " (idx-aligned, valid rows taken)"
    return None, f"skipped: {src} has {len(emb)} rows, expected {int(valid.sum())}"


def load_inputs(split, meta, log=print):
    valid = meta["valid"].to_numpy(dtype=bool)
    embs, sources = {}, {}
    for key, fname in (("a_clip_sar_raw", f"{split}_sar_raw.npy"),
                       ("b_clip_translated", f"{split}_translated.npy"),
                       ("d_clip_optical", f"{split}_optical.npy")):
        embs[key] = l2n(np.load(CLIP_DIR / fname)[valid])
        sources[key] = str(CLIP_DIR / fname)
    r2 = load_route2_ensemble(split, valid, 1.0, "20m", require_all=True)
    if r2 is None:
        raise SystemExit(f"H7 needs (c): route-2 embeddings missing at "
                         f"{ROUTE2_DIR}/seed{{0,1,2}}_frac1.0_s1-20m/{split}.npy")
    embs["c_route2_ensemble"] = r2[0]
    sources["c_route2_ensemble"] = {"seeds": r2[1], "combination": "L2-normalised mean"}
    e, src = load_diffusion_emb(split, valid, len(meta), log)
    if e is not None:
        embs["e_diffusion_mean"] = e
        sources["e_diffusion_mean"] = src
    else:
        log(f"  (e) {src}")
        sources["e_diffusion_mean"] = {"skipped": src}
    return embs, sources


# ------------------------------------------------------------------- probe --

def make_ovr(C):
    return OneVsRestClassifier(
        LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=2000),
        n_jobs=-1)


def fit_probe(X, y, C):
    """Scaler fitted on X, then OvR logistic regression on standardised X."""
    scaler = StandardScaler().fit(X)
    clf = make_ovr(C).fit(scaler.transform(X), y)
    return scaler, clf


def probe_scores(scaler, clf, X):
    return clf.decision_function(scaler.transform(X))


def choose_C(X, y, log=print):
    """5-fold shuffled CV (random_state 0); macro class-wise AP per fold
    (macro over classes present in the held-out fold), mean over folds."""
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    folds = list(kf.split(X))
    for tr, _ in folds:
        assert y[tr].sum(axis=0).min() > 0, "a CV training fold misses a class"
    cv = {}
    for C in C_GRID:
        aps = []
        for tr, te in folds:
            scaler = StandardScaler().fit(X[tr])
            clf = make_ovr(C).fit(scaler.transform(X[tr]), y[tr])
            s = probe_scores(scaler, clf, X[te])
            aps.append(class_ap_fast(y[te], s))
        cv[C] = float(np.mean(aps))
        log(f"    C={C:<5g}  macro AP {cv[C]:.4f}")
    best = max(C_GRID, key=lambda c: cv[c])
    return best, cv


def test_metrics(scaler, clf, X, y, classes):
    s = probe_scores(scaler, clf, X)
    n_pos = y.sum(axis=0)
    per_class = {classes[c]: float(average_precision_score(y[:, c], s[:, c]))
                 for c in np.flatnonzero(n_pos > 0)}
    return {
        "macro_ap": class_ap_fast(y, s),
        "map": float(label_ranking_average_precision_score(y, s)),
        "per_class_ap": per_class,
        "scores": s,
    }


def paired_macro_ap_ci(s_x, s_y, y, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired bootstrap over test patches; macro AP recomputed per resample."""
    rng = np.random.RandomState(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        yy = y[idx]
        diffs[b] = class_ap_fast(yy, s_x[idx]) - class_ap_fast(yy, s_y[idx])
    point = class_ap_fast(y, s_x) - class_ap_fast(y, s_y)
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    return {"point": float(point), "ci95": ci, "ci_excludes_0_above": bool(ci[0] > 0)}


# -------------------------------------------------------------------- main --

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv-only", action="store_true",
                        help="run only the validation cross-validation; test is "
                             "not touched; writes results/probe_cv_validation.json")
    args = parser.parse_args()
    t0 = time.time()

    meta_all = load_split_meta()
    classes = json.loads((DATA_DIR / "labels.json").read_text())

    # ---- probe data: validation, valid rows only ----
    mval = meta_all["validation"]
    valid_val = mval["valid"].to_numpy(dtype=bool)
    y_val = np.load(DATA_DIR / "validation" / "labels.npy").astype(np.int64)[valid_val]
    embs, sources = load_inputs("validation", mval)
    keys = [k for k in embs if k in DISPLAY]
    print(f"probe data: {int(valid_val.sum()):,} valid validation patches; "
          f"inputs: {[DISPLAY[k] for k in keys]}")

    print(f"\n5-fold CV on validation (shuffle, random_state 0), "
          f"macro class-wise AP, C grid {list(C_GRID)}:")
    chosen, cv_scores = {}, {}
    for key in keys:
        print(f"  {DISPLAY[key]}")
        best, cv = choose_C(embs[key], y_val)
        chosen[key] = best
        cv_scores[key] = cv
        print(f"    -> chosen C = {best}")

    if args.cv_only:
        out = {
            "script": "eval_probe.py",
            "prereg": "prereg/addendum_2.md (H7)",
            "note": "cross-validation on the probe data only; test not touched",
            "n_probe_patches": int(valid_val.sum()),
            "cv": {"folds": N_FOLDS, "shuffle": True, "random_state": CV_SEED,
                   "grid": list(C_GRID),
                   "criterion": "macro class-wise AP, mean over folds"},
            "chosen_C": chosen,
            "cv_macro_ap": cv_scores,
            "inputs": sources,
            "runtime_sec": float(time.time() - t0),
        }
        p = RESULTS_DIR / "probe_cv_validation.json"
        p.write_text(json.dumps(out, indent=2, allow_nan=False, default=str) + "\n")
        print(f"\nwrote {p} ({out['runtime_sec']:.1f}s); test not touched")
        return

    # ---- refit on all probe data, evaluate on test ----
    print("\nrefitting on all probe data and evaluating on test ...")
    mtest = meta_all["test"]
    valid_test = mtest["valid"].to_numpy(dtype=bool)
    y_test = np.load(DATA_DIR / "test" / "labels.npy").astype(np.int64)[valid_test]
    embs_test, sources_test = load_inputs("test", mtest)
    keys = [k for k in keys if k in embs_test]

    metrics, scores = {}, {}
    for key in keys:
        t = time.time()
        scaler, clf = fit_probe(embs[key], y_val, chosen[key])
        m = test_metrics(scaler, clf, embs_test[key], y_test, classes)
        metrics[key] = {k: v for k, v in m.items() if k != "scores"}
        scores[key] = m["scores"]
        print(f"    {DISPLAY[key]}: macro AP {m['macro_ap']:.4f}  mAP {m['map']:.4f}"
              f"  ({time.time() - t:.0f}s)")

    rand_map, prior_map, chance_ap = baselines(y_test, len(classes), meta_all)

    print("\nH7 (paired bootstrap, 10,000 resamples, seed 0) ...")
    h7_diff = paired_macro_ap_ci(scores["c_route2_ensemble"],
                                 scores["b_clip_translated"], y_test)
    print(f"    macro AP (c) - (b): {h7_diff['point']:+.4f} CI95 "
          f"[{h7_diff['ci95'][0]:+.4f}, {h7_diff['ci95'][1]:+.4f}]")
    h7 = {
        "rule": ("addendum 2 H7: macro AP of the probe on (c) minus (b); supported "
                 "if the paired-bootstrap CI (10,000 resamples, seed 0) is above 0"),
        "macro_ap_c_minus_b": h7_diff,
        "supported": bool(h7_diff["ci_excludes_0_above"]),
    }
    expl = {}
    for name, xk, yk in (("d_minus_c", "d_clip_optical", "c_route2_ensemble"),
                         ("e_minus_b", "e_diffusion_mean", "b_clip_translated")):
        if xk in scores and yk in scores:
            r = paired_macro_ap_ci(scores[xk], scores[yk], y_test)
            expl[name] = r
            print(f"    exploratory {name}: {r['point']:+.4f} CI95 "
                  f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")

    result = {
        "script": "eval_probe.py",
        "prereg": "prereg/addendum_2.md (H7)",
        "probe": {
            "estimator": "OneVsRestClassifier(LogisticRegression(penalty=l2, "
                         "solver=lbfgs, max_iter=2000))",
            "standardisation": "StandardScaler fitted on the probe (validation) data",
            "fit_split": "validation (unseen by every model), valid rows only",
            "eval_split": "test, valid rows only",
            "cv": {"folds": N_FOLDS, "shuffle": True, "random_state": CV_SEED,
                   "grid": list(C_GRID),
                   "criterion": "macro class-wise AP, mean over folds"},
            "chosen_C": chosen,
            "cv_macro_ap": cv_scores,
        },
        "n_probe_patches": int(valid_val.sum()),
        "n_test_patches": int(valid_test.sum()),
        "inputs_validation": sources,
        "inputs_test": sources_test,
        "metrics": metrics,
        "baseline": {"label_frequency_prior": prior_map},
        "h7": h7,
        "exploratory": expl,
        "runtime_sec": float(time.time() - t0),
    }
    out = RESULTS_DIR / "probe_test.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False, default=str) + "\n")
    print(f"\nwrote {out} ({result['runtime_sec']:.1f}s)")


if __name__ == "__main__":
    main()
