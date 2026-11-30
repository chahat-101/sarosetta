#!/usr/bin/env python3
"""Zero-shot evaluation of the ViT-B/16 improvement run
(prereg/addendum_3.md, "Improvement run"), scored exactly like (c) in
eval_zeroshot: valid test patches only, embeddings loaded as float32 and
re-L2-normalised, text from clip_l14/text.npy. Uses eval_zeroshot's own
functions (eval_input, boot_ci, class_ap_fast, paired_diff_ci); nothing
is copied.

Outputs:
  sample-wise mAP and class-wise retrieval AP with 1,000-resample
  bootstrap CIs (secondary-number convention), plus R-precision and
  per-class AP from eval_input for completeness;
  the paired difference against route-2 seed 0 (ViT-B minus seed 0) on
  both metrics, 10,000-resample paired bootstrap, seed 0 - exploratory,
  no decision rule (the addendum gives none for this run).

Writes results/vitb_zeroshot_test.json.

usage: python3 eval_vitb_zeroshot.py
"""

import json
import time
from pathlib import Path

import numpy as np

from clip_embed import DATA_DIR, OUT_DIR as CLIP_DIR, load_split_meta
from eval_translation import RESULTS_DIR
from eval_zeroshot import (BOOT_SEED, N_BOOT_CI, N_BOOT_HYP, ROUTE2_DIR,
                           boot_ci, class_ap_fast, eval_input, l2n,
                           paired_diff_ci)

VITB_DIR = (ROUTE2_DIR / "seed0_frac1.0_s1-20m-vit_base_patch16_224")
R2_SEED0_DIR = (ROUTE2_DIR / "seed0_frac1.0_s1-20m")


def retrieval_ci(labels, sims, n_boot=N_BOOT_CI, seed=BOOT_SEED):
    """1,000-resample bootstrap CI of the macro retrieval AP."""
    rng = np.random.RandomState(seed)
    n = len(labels)
    aps = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        aps[b] = class_ap_fast(labels[idx], sims[idx])
    return [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))]


def paired_retrieval_diff(labels, sims_x, sims_y, n_boot=N_BOOT_HYP,
                          seed=BOOT_SEED):
    """Paired bootstrap of the retrieval-AP difference (both recomputed per
    resample), as in eval_zeroshot's H4 machinery."""
    rng = np.random.RandomState(seed)
    n = len(labels)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        lab = labels[idx]
        diffs[b] = (class_ap_fast(lab, sims_x[idx]) - class_ap_fast(lab, sims_y[idx]))
    point = class_ap_fast(labels, sims_x) - class_ap_fast(labels, sims_y)
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    return {"point": float(point), "ci95": ci}


def block(res, labels):
    m = res["metrics"]
    return {
        "map": m["map"],
        "map_ci95": boot_ci(res["ap"], N_BOOT_CI),
        "retrieval_ap_macro": m["retrieval_ap_macro"],
        "retrieval_ap_ci95": retrieval_ci(labels, res["sims"]),
        "r_precision_macro": m["r_precision_macro"],
        "per_class_ap": m["per_class_ap"],
    }


def main():
    t0 = time.time()
    meta_all = load_split_meta()
    classes = json.loads((DATA_DIR / "labels.json").read_text())
    text = l2n(np.load(CLIP_DIR / "text.npy"))

    valid = meta_all["test"]["valid"].to_numpy(dtype=bool)
    labels = np.load(DATA_DIR / "test" / "labels.npy").astype(np.int64)[valid]

    emb_vitb = l2n(np.load(VITB_DIR / "test.npy")[valid])
    emb_s0 = l2n(np.load(R2_SEED0_DIR / "test.npy")[valid])
    res_v = eval_input(emb_vitb, labels, text, classes)
    res_s = eval_input(emb_s0, labels, text, classes)

    result = {
        "script": "eval_vitb_zeroshot.py",
        "prereg": ("prereg/addendum_3.md, improvement run: evaluated "
                   "zero-shot like (c); exploratory, no decision rule"),
        "n_valid": int(valid.sum()),
        "vitb": block(res_v, labels),
        "route2_seed0_reference": block(res_s, labels),
        "paired_vitb_minus_seed0": {
            "map": dict(zip(("point", "ci95"),
                            paired_diff_ci(res_v["ap"], res_s["ap"],
                                           n_boot=N_BOOT_HYP))),
            "retrieval_ap_macro": paired_retrieval_diff(labels, res_v["sims"],
                                                        res_s["sims"]),
            "bootstrap": {"n_resamples": N_BOOT_HYP, "seed": BOOT_SEED,
                          "unit": "patches (valid test rows)"},
        },
        "runtime_sec": float(time.time() - t0),
    }
    out = RESULTS_DIR / "vitb_zeroshot_test.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False,
                              default=str) + "\n")
    v = result["vitb"]
    s = result["route2_seed0_reference"]
    print(f"ViT-B:      mAP {v['map']:.4f} {v['map_ci95']}  "
          f"retrieval {v['retrieval_ap_macro']:.4f} {v['retrieval_ap_ci95']}")
    print(f"route2 s0:  mAP {s['map']:.4f} {s['map_ci95']}  "
          f"retrieval {s['retrieval_ap_macro']:.4f} {s['retrieval_ap_ci95']}")
    d = result["paired_vitb_minus_seed0"]
    print(f"paired ViT-B - s0:  mAP {d['map']['point']:+.4f} {d['map']['ci95']}  "
          f"retrieval {d['retrieval_ap_macro']['point']:+.4f} "
          f"{d['retrieval_ap_macro']['ci95']}")
    print(f"wrote {out} ({result['runtime_sec']:.1f}s)")


if __name__ == "__main__":
    main()
