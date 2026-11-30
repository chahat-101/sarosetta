#!/usr/bin/env python3
"""Copernicus-Bench BigEarthNet-S1 benchmark, implementing
prereg/addendum_3.md exactly (H9).

Data: the Copernicus-Bench BigEarthNet 5% split (11,894 / 6,117 / 5,991
patches, ALL patches, NO quality filter), patch ids and labels from
~/data/cbench_ben/l2_bigearthnet_s1s2/metadata-5%.parquet. Every 5% patch
is mapped to a row of our 10% arrays via patch_id (asserted; the 5% test
patches lie inside our test split). Sentinel-1 only.

Features: recomputed from the route-2 encoder checkpoints (copied from
gs://sarosetta-chahat/ckpt/route2/<run>/last.pt if missing) with OUR
preprocessing (train_sar_encoder's pipeline, imported, not copied):
s1 multi-looked to 20 m (or the 10 m array for the 10 m run), VV, VH,
VV-VH in dB clipped to our train p1/p99, [0, 1], bicubic 224, ImageNet
mean/std; the encoder output is L2-normalised. Train patches get FOUR
flip variants (identity, horizontal, vertical, both; flips applied at
224, after the resize, as in the Copernicus-Bench transform order).

Inputs:
  ensemble (primary)  the L2-normalised mean of the 768-d outputs of the
                       3 route-2 seeds (frac1.0_s1-20m)
  seed0 (secondary)    route-2 seed 0 alone, a single encoder
  s1_10m (secondary)   the 10 m route-2 run (seed 0), 120->224
  vitb (later)         the ViT-B/16 improvement run (seed 0), when its
                       checkpoint exists (~/ckpt/route2/*vitb*/last.pt)

Protocol (frozen encoder + head, as in their code): BatchNorm1d(affine=
False, eps=1e-6) + linear to 19, weights trunc_normal std 0.01, no
dropout; MultiLabelSoftMarginLoss; SGD momentum 0, weight decay 1e-4,
batch 64, 50 epochs; OneCycleLR(max_lr=lr, cosine, pct_start=0, stepped
per batch - if PyTorch rejects pct_start=0, a per-step cosine decay from
lr with no warmup is used instead, and the fallback is recorded). Each
epoch draws one of the four flip variants per train patch with the run's
seed. Metric: torchmetrics multilabel_average_precision(sigmoid(logits),
target, num_labels=19, average="micro") * 100; best-val-epoch checkpoint
selects the test score. lr grid {0.01, 0.1, 1, 10} chosen by seed-0 best
validation micro mAP; seeds 0, 1, 2 then run at that lr (seed 0's grid
run is reused); reported mean and std over the three seeds.

H9: the ensemble's test micro mAP averaged over the three seeds; CI by
bootstrap over test patches, 10,000 resamples, seed 0, recomputing the
three runs' micro mAP and their mean per resample. Supported if the 95%
CI lower bound is at or above 70.5 (DOFA, the low end of the published
pretrained range). Descriptive: whether the lower bound is above 78.7
(SoftCon, the best published). Published Table-4 reference: Supervised
ViT-S 71.5, Supervised ViT-B 70.6, Random ViT-B 63.8, SoftCon 78.7,
CROMA 70.8, DOFA 70.5, Copernicus-FM 77.9. The published numbers carry
run-to-run std, not test-set CIs, so the comparison is against their
point values.

Output: results/benchmark_test.json. --dry-run: 2 epochs, seed 0 only,
lr 1.0, primary ensemble only, no test evaluation, writes only
/tmp/benchmark_dry_run.json with the shape and metric cross-checks.

usage: python3 eval_benchmark.py [--dry-run]
"""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torchmetrics.functional.classification import multilabel_average_precision

from eval_zeroshot import class_ap_fast, l2n
from train_sar_encoder import (CKPT_ROOT, DATA_DIR, false_color, s1_bounds,
                               to_model_input)

# same 19-name list and order as build_dataset.CLASSES_19, read from the saved file
CLASSES_19 = json.loads((DATA_DIR / "labels.json").read_text())

REPO = Path(__file__).resolve().parent
RESULTS_DIR = REPO / "results"
BENCH_DIR = Path("~/data/cbench_ben/l2_bigearthnet_s1s2").expanduser()
PARQUET_5 = BENCH_DIR / "metadata-5%.parquet"
GCS_ROUTE2 = "gs://sarosetta-chahat/ckpt/route2"

RUNS_20M = [f"seed{s}_frac1.0_s1-20m" for s in (0, 1, 2)]
RUN_10M = "seed0_frac1.0_s1-10m"
LR_GRID = (0.01, 0.1, 1.0, 10.0)
EPOCHS = 50
BATCH = 64
WEIGHT_DECAY = 1e-4
SEEDS = (0, 1, 2)
N_BOOT = 10_000
BOOT_SEED = 0
FEAT_BATCH = 256
N_CLASSES = 19
DOFA, SOFTCON = 70.5, 78.7
PUBLISHED = {"Supervised ViT-S/16": 71.5, "Supervised ViT-B/16": 70.6,
             "Random ViT-B/16": 63.8, "SoftCon ViT-B/14": 78.7,
             "CROMA ViT-B/8": 70.8, "DOFA ViT-B/16": 70.5,
             "Copernicus-FM ViT-B/16": 77.9}


# ------------------------------------------------------------------- data ---

def load_bench(log=print):
    """5% split rows -> our (split, idx) rows + 19-class multi-hot labels."""
    p5 = pd.read_parquet(PARQUET_5)
    meta = pd.read_parquet(DATA_DIR / "meta.parquet")
    ours = meta.set_index("patch_id")
    rows, labels = {}, {}
    for split in ("train", "validation", "test"):
        q = p5[p5["split"] == split]
        idx_of = ours.loc[q["patch_id"].tolist()]
        assert (idx_of["split"].to_numpy() == split).all(), \
            f"5% {split} patches disagree with our split"
        ours_split = idx_of["split"].to_numpy()
        our_idx = idx_of["idx"].to_numpy()
        lab = np.zeros((len(q), N_CLASSES), np.int64)
        cls = {c: i for i, c in enumerate(CLASSES_19)}
        for i, ls in enumerate(q["labels"]):
            lab[i, [cls[c] for c in ls]] = 1
        rows[split] = (str(ours_split[0]), our_idx)
        labels[split] = lab
        log(f"  {split}: {len(q):,} patches (no quality filter)")
    return rows, labels


# --------------------------------------------------------------- features ---

def ensure_ckpt(run, log=print):
    p = CKPT_ROOT / run / "last.pt"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        log(f"  downloading {run}/last.pt from the bucket ...")
        r = subprocess.run(["gsutil", "cp", f"{GCS_ROUTE2}/{run}/last.pt", str(p)],
                           capture_output=True, text=True, timeout=1200)
        if r.returncode != 0:
            raise SystemExit(f"checkpoint download failed for {run}: {r.stderr}")
    return p


def vitb_run():
    """The improvement run's directory, when it exists (addendum 3)."""
    for pat in ("*vit_base*", "*vitb*"):
        for p in sorted(CKPT_ROOT.glob(pat)):
            if (p / "last.pt").exists():
                return p.name
    return None


def encoder_features(run, res, arch, rows, stats, log=print):
    """Frozen-encoder features with our preprocessing.

    rows: {'train': (our_split, idx), 'validation': (our_split, idx)}.
    Train gets 4 flip variants (id, h, v, hv; flips at 224, after the
    resize, as in their transform order); validation gets identity only.
    Returns {'train': (N, 4, 768), 'validation': (Nv, 768)} float32.
    """
    model = timm.create_model(arch, pretrained=False, num_classes=768)
    model = model.cuda().eval()
    model.load_state_dict(torch.load(CKPT_ROOT / run / "last.pt",
                                     map_location="cuda")["model"])
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1).cuda()
    std = torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1).cuda()
    lo, hi = s1_bounds(stats, res)
    out = {}
    for split, (our_split, idx) in rows.items():
        arr = np.load(DATA_DIR / our_split / f"s1_{res}.npy", mmap_mode="r")
        n_var = 4 if split == "train" else 1
        feats = np.empty((len(idx), n_var, 768), np.float32)
        t0 = time.time()
        for s in range(0, len(idx), FEAT_BATCH):
            chunk = idx[s:s + FEAT_BATCH]
            b = false_color(arr, lo, hi, chunk)
            x = to_model_input(torch.from_numpy(b).cuda(), mean, std)
            with torch.no_grad():
                if n_var == 1:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        e = model(x).float()
                    feats[s:s + len(x), 0] = F.normalize(e, dim=-1).cpu().numpy()
                else:
                    for v, (fw, fh) in enumerate(((False, False), (True, False),
                                                 (False, True), (True, True))):
                        xv = torch.flip(x, dims=[3]) if fw else x
                        xv = torch.flip(xv, dims=[2]) if fh else xv
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            e = model(xv).float()
                        feats[s:s + len(x), v] = F.normalize(e, dim=-1).cpu().numpy()
        out[split] = feats[:, 0] if n_var == 1 else feats
        log(f"    {run} {split}: {out[split].shape} "
            f"({time.time() - t0:.1f}s, {n_var} flip variant(s))")
    del model
    torch.cuda.empty_cache()
    return out


def ensemble_features(seed_feats):
    """L2-normalised mean of the 3 seeds' features, per flip variant."""
    out = {}
    for split in seed_feats[0]:
        stack = np.stack([f[split] for f in seed_feats], axis=0)  # (3, N, V, 768)
        m = stack.mean(axis=0)
        shp = m.shape
        out[split] = l2n(m.reshape(-1, 768)).reshape(shp)
    return out


# -------------------------------------------------------------- head/proto --

class Head(nn.Module):
    """BatchNorm1d(affine=False, eps=1e-6) + linear, as in their code."""

    def __init__(self, dim, n_classes=N_CLASSES):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim, affine=False, eps=1e-6)
        self.fc = nn.Linear(dim, n_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(self.bn(x))


def micro_map(logits, targets):
    """Their metric: torchmetrics multilabel_average_precision, micro."""
    score = torch.sigmoid(logits).detach()
    return float(multilabel_average_precision(
        score, targets, num_labels=N_CLASSES, average="micro") * 100)


def fast_micro_ap(y, s):
    """Tie-exact micro AP over all (patch, class) pairs, for the bootstrap
    (class_ap_fast with a single flattened column). Asserted against
    torchmetrics wherever the point estimate matters."""
    return class_ap_fast(y.reshape(-1, 1), s.reshape(-1, 1))


def train_head(feats, y, feats_val, y_val, lr, seed, epochs, log=print):
    """One (seed, lr) run. Returns best-epoch state + curves."""
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    n, dim = feats.shape[0], feats.shape[-1]
    head = Head(dim).to(dev)
    opt = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.0,
                          weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(n / BATCH)
    total_steps = steps_per_epoch * epochs
    sched_name = "onecycle_cos_pct0"
    try:
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=total_steps,
            anneal_strategy="cos", pct_start=0.0)
    except ValueError:
        sched, sched_name = None, "manual_cosine_no_warmup"
    crit = nn.MultiLabelSoftMarginLoss()
    yt = torch.from_numpy(y).float().to(dev)
    yvt = torch.from_numpy(y_val).to(dev)
    xvt = torch.from_numpy(np.asarray(feats_val)).to(dev)
    rng = np.random.RandomState(seed)          # variant draws + batch order
    best = {"val": -1.0, "epoch": -1, "state": None}
    step = 0
    for epoch in range(epochs):
        variants = rng.randint(0, 4, n)
        perm = rng.permutation(n)
        head.train()
        for i in range(0, n, BATCH):
            r = perm[i:i + BATCH]
            xb = torch.from_numpy(feats[r, variants[r]]).to(dev)
            logits = head(xb)
            loss = crit(logits, yt[r])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            else:
                for g in opt.param_groups:
                    g["lr"] = lr * 0.5 * (1.0 + math.cos(
                        math.pi * min(step / total_steps, 1.0)))
            step += 1
        head.eval()
        with torch.no_grad():
            val_map = micro_map(head(xvt), yvt)
        if val_map > best["val"]:
            best = {"val": val_map, "epoch": epoch + 1,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in head.state_dict().items()}}
    best["scheduler"] = sched_name
    best["lr"] = lr
    best["seed"] = seed
    log(f"    seed {seed}, lr {lr:g}: best epoch {best['epoch']}, "
        f"val micro mAP {best['val']:.2f} ({sched_name})")
    return best


def test_scores(best, feats_test, y_test, log=print):
    """Test micro mAP + logits at the best-val epoch."""
    dev = torch.device("cuda")
    head = Head(feats_test.shape[-1]).to(dev).eval()
    head.load_state_dict({k: v.to(dev) for k, v in best["state"].items()})
    xt = torch.from_numpy(np.asarray(feats_test)).to(dev)
    yt = torch.from_numpy(y_test).to(dev)
    with torch.no_grad():
        logits = head(xt)
    m = micro_map(logits, yt)
    s = torch.sigmoid(logits).cpu().numpy()
    assert np.isclose(fast_micro_ap(y_test, s) * 100, m, atol=1e-6), \
        "fast micro AP disagrees with torchmetrics"
    log(f"    seed {best['seed']}: test micro mAP {m:.2f} @ epoch {best['epoch']}")
    return {"test_micro_map": m, "logits_sigmoid": s}


def run_input(feats, labels, log=print):
    """Full protocol for one input: lr grid on seed 0, then seeds 0/1/2."""
    grid = {}
    for lr in LR_GRID:
        best = train_head(feats["train"], labels["train"],
                          feats["validation"], labels["validation"],
                          lr, seed=0, epochs=EPOCHS, log=log)
        grid[lr] = best
    chosen = max(LR_GRID, key=lambda c: grid[c]["val"])
    log(f"  chosen lr = {chosen} (seed-0 best val micro mAP)")
    runs = {0: grid[chosen]}
    for seed in (1, 2):
        runs[seed] = train_head(feats["train"], labels["train"],
                                feats["validation"], labels["validation"],
                                chosen, seed=seed, epochs=EPOCHS, log=log)
    out = {"chosen_lr": chosen,
           "grid_val": {f"{lr:g}": grid[lr]["val"] for lr in LR_GRID},
           "seeds": {}}
    for seed, best in runs.items():
        t = test_scores(best, feats["test"], labels["test"], log=log)
        out["seeds"][str(seed)] = {
            "best_epoch": best["epoch"], "best_val_micro_map": best["val"],
            "test_micro_map": t["test_micro_map"],
            "scheduler": best["scheduler"]}
        out.setdefault("_logits", {})[seed] = t["logits_sigmoid"]
    vals = [out["seeds"][str(s)]["test_micro_map"] for s in SEEDS]
    out["test_micro_map_mean"] = float(np.mean(vals))
    out["test_micro_map_std"] = float(np.std(vals))
    return out


def h9_bootstrap(seed_logits, y_test, log=print):
    """H9: mean over the 3 seeds of test micro mAP; paired bootstrap over
    test patches (10,000 resamples, seed 0) recomputing the three runs'
    micro mAP and their mean per resample."""
    point = float(np.mean([fast_micro_ap(y_test, s) for s in seed_logits]))
    n = len(y_test)
    rng = np.random.RandomState(BOOT_SEED)
    means = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.randint(0, n, n)
        yy = y_test[idx]
        means[b] = np.mean([fast_micro_ap(yy, s[idx]) for s in seed_logits])
    ci = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    log(f"  H9: statistic {point * 100:.2f} CI95 "
        f"[{ci[0] * 100:.2f}, {ci[1] * 100:.2f}]")
    return {
        "statistic_percent": point * 100,
        "ci95_percent": [ci[0] * 100, ci[1] * 100],
        "supported": bool(ci[0] * 100 >= DOFA),
        "lower_bound_above_softcon": bool(ci[0] * 100 > SOFTCON),
        "rule": ("addendum 3 H9: supported if the 95% CI lower bound of the "
                 "3-seed mean test micro mAP is at or above 70.5 (DOFA)"),
    }


# -------------------------------------------------------------------- main --

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="pipeline test: 2 epochs, seed 0 only, lr 1.0, "
                             "primary ensemble only, no test evaluation; "
                             "writes /tmp/benchmark_dry_run.json only")
    parser.add_argument("--vitb-only", action="store_true",
                        help="run only the ViT-B improvement row (same protocol: "
                             "lr grid on seed 0 + seeds 0/1/2) and merge it "
                             "into the existing results/benchmark_test.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    dev = torch.device("cuda")
    t0 = time.time()
    log = print

    stats = json.loads((DATA_DIR / "norm_stats.json").read_text())
    log("Copernicus-Bench BigEarthNet 5% split (no quality filter):")
    rows, labels = load_bench(log)

    if args.vitb_only:
        p = RESULTS_DIR / "benchmark_test.json"
        if not p.exists():
            raise SystemExit(f"--vitb-only needs the existing benchmark run: "
                             f"{p} not found")
        bench = json.loads(p.read_text())
        vitb = vitb_run()
        if vitb is None:
            raise SystemExit("ViT-B improvement checkpoint not found under "
                             f"{CKPT_ROOT} (*vit_base*)")
        log(f"computing features: ViT-B improvement run ({vitb}) ...")
        feats = encoder_features(vitb, "20m", "vit_base_patch16_224",
                                  rows, stats, log)
        log("benchmarking vitb ...")
        bench["inputs"]["vitb"] = run_input(feats, labels, log=log)
        bench["vitb_runtime_sec"] = float(time.time() - t0)
        p.write_text(json.dumps(bench, indent=2, allow_nan=False,
                                default=str) + "\n")
        log(f"merged the vitb row into {p} "
            f"({bench['vitb_runtime_sec']:.1f}s)")
        return

    inputs = {}
    if args.dry_run:
        log("computing features: primary ensemble (3 route-2 seeds, 20 m) ...")
        seed_feats = []
        for run in RUNS_20M:
            ensure_ckpt(run, log)
            seed_feats.append(encoder_features(run, "20m", "vit_small_patch16_224",
                                               rows, stats, log))
        inputs["ensemble"] = ensemble_features(seed_feats)
        inputs["seed0"] = seed_feats[0]           # shapes reported only
        runs = {0: train_head(inputs["ensemble"]["train"], labels["train"],
                              inputs["ensemble"]["validation"], labels["validation"],
                              lr=1.0, seed=0, epochs=2, log=log)}
        # metric cross-check: torchmetrics micro mAP vs sklearn's micro AP
        head = Head(768).to(dev).eval()
        head.load_state_dict({k: v.to(dev) for k, v in runs[0]["state"].items()})
        with torch.no_grad():
            logits = head(torch.from_numpy(
                inputs["ensemble"]["validation"]).to(dev))
        s = torch.sigmoid(logits).cpu().numpy()
        tm = micro_map(logits, torch.from_numpy(labels["validation"]).to(dev))
        sk = float(average_precision_score(labels["validation"].reshape(-1),
                                            s.reshape(-1))) * 100
        fast = fast_micro_ap(labels["validation"], s) * 100
        log(f"  metric cross-check (validation): torchmetrics micro mAP "
            f"{tm:.6f}  sklearn micro AP {sk:.6f}  fast micro AP {fast:.6f}")
        assert np.isclose(tm, sk, atol=1e-4), "torchmetrics vs sklearn mismatch"
        assert np.isclose(tm, fast, atol=1e-6), "fast micro AP mismatch"
        out = {
            "dry_run": True,
            "shapes": {k: {s: tuple(v[s].shape) for s in ("train", "validation")}
                       for k, v in inputs.items()},
            "labels": {s: tuple(labels[s].shape) for s in labels},
            "seed0_run": {"best_epoch": runs[0]["epoch"], "val": runs[0]["val"],
                          "scheduler": runs[0]["scheduler"]},
            "metric_cross_check": {"torchmetrics_micro_map": tm,
                                   "sklearn_micro_ap": sk, "fast_micro_ap": fast},
            "runtime_sec": float(time.time() - t0),
        }
        p = Path("/tmp/benchmark_dry_run.json")
        p.write_text(json.dumps(out, indent=2, default=str) + "\n")
        log(f"wrote {p} ({out['runtime_sec']:.1f}s); test not touched")
        return

    # ---- full run ----
    log("computing features: route-2 seeds (20 m) ...")
    seed_feats = []
    for run in RUNS_20M:
        ensure_ckpt(run, log)
        seed_feats.append(encoder_features(run, "20m", "vit_small_patch16_224",
                                           rows, stats, log))
    log("computing features: 10 m run ...")
    ensure_ckpt(RUN_10M, log)
    feats_10m = encoder_features(RUN_10M, "10m", "vit_small_patch16_224",
                                 rows, stats, log)
    inputs_all = {"ensemble": ensemble_features(seed_feats),
                  "seed0": seed_feats[0], "s1_10m": feats_10m}
    vitb = vitb_run()
    if vitb is not None:
        log(f"computing features: ViT-B improvement run ({vitb}) ...")
        inputs_all["vitb"] = encoder_features(vitb, "20m", "vit_base_patch16_224",
                                              rows, stats, log)
    else:
        log("  ViT-B improvement run not found: skipped (addendum 3, "
            "'reported whatever it scores' when it exists)")

    results = {}
    for name, feats in inputs_all.items():
        log(f"benchmarking {name} ...")
        results[name] = run_input(feats, labels, log=log)

    h9 = h9_bootstrap([results["ensemble"]["_logits"][s] for s in SEEDS],
                      labels["test"], log=log)
    for name in results:
        results[name].pop("_logits", None)

    out = {
        "script": "eval_benchmark.py",
        "prereg": "prereg/addendum_3.md (H9)",
        "protocol": {
            "data": "Copernicus-Bench BigEarthNet 5% split, all patches, "
                    "no quality filter, metadata-5%.parquet",
            "features": "route-2 encoder checkpoints (bucket), our preprocessing, "
                        "L2-normalised outputs, 4 train flip variants",
            "head": "BatchNorm1d(affine=False, eps=1e-6) + Linear, trunc_normal "
                    "std 0.01, no dropout",
            "loss": "MultiLabelSoftMarginLoss",
            "optimizer": f"SGD momentum 0, weight decay {WEIGHT_DECAY:g}, "
                         f"batch {BATCH}, {EPOCHS} epochs",
            "scheduler": results["ensemble"]["seeds"]["0"].get("scheduler"),
            "lr_grid": list(LR_GRID), "chosen_lr": results["ensemble"]["chosen_lr"],
            "seeds": list(SEEDS),
            "metric": "torchmetrics multilabel_average_precision, "
                      "average='micro', num_labels=19, x100",
            "selection": "epoch with the best validation micro mAP; test at "
                         "that epoch",
            "in_domain_note": ("the 5% train patches are inside our encoders' "
                               "unlabelled pre-training split - an advantage "
                               "the published models do not have"),
        },
        "counts": {s: int(labels[s].shape[0]) for s in labels},
        "inputs": results,
        "published_reference_percent": PUBLISHED,
        "h9": h9,
        "runtime_sec": float(time.time() - t0),
    }
    p = RESULTS_DIR / "benchmark_test.json"
    p.write_text(json.dumps(out, indent=2, allow_nan=False, default=str) + "\n")
    log(f"wrote {p} ({out['runtime_sec']:.1f}s)")


if __name__ == "__main__":
    main()
