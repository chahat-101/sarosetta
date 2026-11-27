#!/usr/bin/env python3
"""Pack the Copernicus-Bench BigEarthNet v2 10% S1+S2 subset into .npy arrays.

usage: python build_dataset.py [--src ~/data/cbench_ben] [--out ~/data/sarosetta_20m] [--workers N] [--rebuild]

Writes {train,validation,test}/{s1_20m,s1_10m,s2_rgb,labels}.npy plus meta.parquet (row `idx` of each split's
arrays, `valid` flag), labels.json, norm_stats.json (valid train patches), norm_stats_unfiltered.json (all train
patches) and samples.png. Existing arrays are reused unless --rebuild is given.

Band order (from Copernicus-Bench senbench_benv2_wrapper.py): S1 channels = VV, VH; S2 0-based channels 3,2,1 = B04,B03,B02.
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

SPLITS = ["train", "validation", "test"]
CLASSES_19 = [  # torchgeo.datasets.BigEarthNet.class_sets[19]
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
]
S2_RGB_CHANNELS = [3, 2, 1]
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
PATCH_RE = (r"^S2[AB]_MSIL2A_(?P<date>\d{8})T\d{6}_N\d{4}_R\d{3}_T(?P<tile>\d{2}[A-Z]{3})"
            r"_(?P<row>\d+)_(?P<col>\d+)$")
ARRAYS = {
    "s1_20m": ((2, 60, 60), np.float32),
    "s1_10m": ((2, 120, 120), np.float32),
    "s2_rgb": ((3, 60, 60), np.uint16),
}
ALL_ARRAYS = {**ARRAYS, "labels": ((len(CLASSES_19),), np.uint8)}
BAND_NAMES = {"s1_20m": ["VV", "VH"], "s1_10m": ["VV", "VH"], "s2_rgb": ["B04", "B03", "B02"]}
DARK_VALUE, DARK_MAX_FRAC = 1, 0.5  # invalid if > 50% of pixels are <= 1 in any RGB band
META_COLS = ["patch_id", "s1_name", "split", "idx", "tile", "row", "col", "country", "date", "month", "season", "valid"]


def tif_path(root, name, n_suffix):
    # <root>/<product>/<name>/<name>_allbands.tif; product = name without row/col (and tile, for S1)
    product = "_".join(name.split("_")[:-n_suffix])
    return root / product / name / f"{name}_allbands.tif"


def load_meta(src):
    meta = pd.read_parquet(src / "l2_bigearthnet_s1s2" / "metadata-10%.parquet")
    parts = meta["patch_id"].str.extract(PATCH_RE)
    assert parts.notna().all().all(), "unparseable patch_id"
    date = pd.to_datetime(parts["date"], format="%Y%m%d")
    meta = meta.assign(tile=parts["tile"], row=parts["row"].astype(int), col=parts["col"].astype(int),
                       date=date.dt.date, month=date.dt.month, season=date.dt.month.map(SEASONS))
    assert set(meta["split"]) == set(SPLITS), set(meta["split"])
    assert meta["patch_id"].is_unique
    meta["split"] = pd.Categorical(meta["split"], SPLITS)
    meta = meta.sort_values(["split", "patch_id"]).reset_index(drop=True)
    meta["idx"] = meta.groupby("split", observed=True).cumcount()
    meta["s2_path"] = [str(tif_path(src / "BigEarthNet-S2-10%", p, 2)) for p in meta["patch_id"]]
    meta["s1_path"] = [str(tif_path(src / "BigEarthNet-S1-10%", p, 3)) for p in meta["s1_name"]]
    missing = [p for p in [*meta["s2_path"], *meta["s1_path"]] if not os.path.exists(p)]
    assert not missing, f"{len(missing)} missing files, e.g. {missing[:3]}"
    return meta


def multi_hot(labels):
    unknown = sorted({l for ls in labels for l in ls} - set(CLASSES_19))
    assert not unknown, f"labels not in the 19-class set: {unknown}"
    assert all(len(ls) > 0 for ls in labels), "patch with no labels"
    idx = {c: i for i, c in enumerate(CLASSES_19)}
    out = np.zeros((len(labels), len(CLASSES_19)), np.uint8)
    for i, ls in enumerate(labels):
        out[i, [idx[l] for l in ls]] = 1
    return out


def load_patch(paths):
    s1_path, s2_path = paths
    with rasterio.open(s1_path) as ds:
        s1 = ds.read()
    with rasterio.open(s2_path) as ds:
        s2 = ds.read()
    assert s1.shape == (2, 120, 120) and s1.dtype == np.float32, (s1_path, s1.shape, s1.dtype)
    assert s2.shape == (12, 60, 60) and s2.dtype == np.uint16, (s2_path, s2.shape, s2.dtype)
    assert np.isfinite(s1).all(), f"non-finite S1 values in {s1_path}"
    lin = 10.0 ** (s1.astype(np.float64) / 10.0)
    s1_20m = (10.0 * np.log10(lin.reshape(2, 60, 2, 60, 2).mean(axis=(2, 4)))).astype(np.float32)
    assert np.isfinite(s1_20m).all(), f"non-finite pooled S1 in {s1_path}"
    return s1_20m, s1, s2[S2_RGB_CHANNELS]


def arrays_exist(out_dir, n):
    for k, (shp, dt) in ALL_ARRAYS.items():
        p = out_dir / f"{k}.npy"
        if not p.exists():
            return False
        a = np.load(p, mmap_mode="r")
        if a.shape != (n, *shp) or a.dtype != dt:
            return False
    return True


def build_split(meta_split, out_dir, workers):
    n = len(meta_split)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrs = {k: np.lib.format.open_memmap(out_dir / f"{k}.npy", mode="w+", dtype=dt, shape=(n, *shp))
            for k, (shp, dt) in ARRAYS.items()}
    paths = list(zip(meta_split["s1_path"], meta_split["s2_path"]))
    with Pool(workers) as pool:
        for i, (s1_20m, s1_10m, s2_rgb) in enumerate(pool.imap(load_patch, paths, chunksize=64)):
            arrs["s1_20m"][i], arrs["s1_10m"][i], arrs["s2_rgb"][i] = s1_20m, s1_10m, s2_rgb
    for a in arrs.values():
        a.flush()
    del arrs
    np.save(out_dir / "labels.npy", multi_hot(meta_split["labels"]))


def verify_split(out_dir, meta_split, chunk=4096):
    n = len(meta_split)
    for k, (shp, dt) in ALL_ARRAYS.items():
        a = np.load(out_dir / f"{k}.npy", mmap_mode="r")
        assert a.shape == (n, *shp) and a.dtype == dt, (k, a.shape, a.dtype)
        if np.issubdtype(a.dtype, np.floating):
            for i in range(0, n, chunk):
                assert np.isfinite(a[i:i + chunk]).all(), f"{out_dir.name}/{k}: NaN/inf in rows {i}..{i + chunk}"
    labels = np.load(out_dir / "labels.npy")
    assert (labels == multi_hot(meta_split["labels"])).all(), f"{out_dir.name}/labels.npy doesn't match metadata"


def valid_mask(out_dir):
    s2 = np.load(out_dir / "s2_rgb.npy", mmap_mode="r")
    dark_frac = (np.asarray(s2) <= DARK_VALUE).mean(axis=(2, 3))  # (N, 3)
    return ~(dark_frac > DARK_MAX_FRAC).any(axis=1)


def percentiles(x):
    p1, p99 = np.percentile(x, [1, 99], overwrite_input=True)
    return {"p1": float(p1), "p99": float(p99)}


def norm_stats(train_dir, rows):
    stats = {}
    for k in ARRAYS:
        a = np.load(train_dir / f"{k}.npy", mmap_mode="r")
        stats[k] = {b: percentiles(a[rows, i].astype(np.float32).ravel()) for i, b in enumerate(BAND_NAMES[k])}
    s1 = np.load(train_dir / "s1_20m.npy", mmap_mode="r")[rows]
    stats["s1_20m_vv_minus_vh"] = {"VV-VH": percentiles((s1[:, 0] - s1[:, 1]).ravel())}  # samples.png only
    return stats


def scale(x, s):
    return np.clip((x.astype(np.float32) - s["p1"]) / (s["p99"] - s["p1"]), 0, 1)


def save_samples(out, meta, stats, path, n=6, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = meta[meta["split"] == "test"].sample(n, random_state=seed).sort_values("idx")
    s1 = np.load(out / "test" / "s1_20m.npy", mmap_mode="r")
    s2 = np.load(out / "test" / "s2_rgb.npy", mmap_mode="r")
    fig, axes = plt.subplots(n // 2, 4, figsize=(13, 3.6 * (n // 2)))
    for k, (_, r) in enumerate(test.iterrows()):
        vv, vh = s1[r["idx"]]
        fc = np.stack([scale(vv, stats["s1_20m"]["VV"]), scale(vh, stats["s1_20m"]["VH"]),
                       scale(vv - vh, stats["s1_20m_vv_minus_vh"]["VV-VH"])], axis=-1)
        rgb = np.stack([scale(c, stats["s2_rgb"][b]) for c, b in zip(s2[r["idx"]], BAND_NAMES["s2_rgb"])], axis=-1)
        ax1, ax2 = axes.flat[2 * k], axes.flat[2 * k + 1]
        ax1.imshow(fc)
        ax2.imshow(rgb)
        ax1.set_title(f"S1 (VV, VH, VV-VH)\n{r['tile']} {r['row']}_{r['col']} {r['date']}", fontsize=9)
        ax2.set_title("S2 RGB (B04, B03, B02)\n" + "; ".join(l[:22] for l in r["labels"][:3]), fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("test patches, 20 m, each band clipped to valid-train p1/p99")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def print_stats(title, stats):
    print(f"\n{title}:")
    for k, bands in stats.items():
        for b, s in bands.items():
            print(f"  {k:>20} {b:>6}: p1={s['p1']:10.4f}  p99={s['p99']:10.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="~/data/cbench_ben")
    ap.add_argument("--out", default="~/data/sarosetta_20m")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--rebuild", action="store_true", help="rebuild arrays and unfiltered stats even if present")
    args = ap.parse_args()
    src, out = Path(args.src).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    meta = load_meta(src)
    multi_hot(meta["labels"])  # fail fast on unknown label strings
    n_labels = len({l for ls in meta["labels"] for l in ls})
    print(f"{len(meta):,} patches; all {n_labels} distinct label strings map to the 19 torchgeo classes")
    print(meta["split"].value_counts().reindex(SPLITS).to_string())

    old_meta = out / "meta.parquet"
    if old_meta.exists() and not args.rebuild:  # reused arrays must be in the same row order
        old = pd.read_parquet(old_meta, columns=["patch_id", "split", "idx"])
        new = meta[["patch_id", "split", "idx"]].astype({"split": str})
        assert old.astype({"split": str}).equals(new), "row order differs from existing meta.parquet; use --rebuild"

    for split in SPLITS:
        m = meta[meta["split"] == split]
        if args.rebuild or not arrays_exist(out / split, len(m)):
            print(f"building {split} ({len(m):,} patches) with {args.workers} workers ...", flush=True)
            build_split(m, out / split, args.workers)
        else:
            print(f"reusing {split} arrays")
        verify_split(out / split, m)
        meta.loc[m.index, "valid"] = valid_mask(out / split)
    meta["valid"] = meta["valid"].astype(bool)
    print("OK: all shapes and dtypes as expected, no NaN/inf, labels match metadata")

    meta[META_COLS].to_parquet(out / "meta.parquet", index=False)
    (out / "labels.json").write_text(json.dumps(CLASSES_19, indent=2) + "\n")

    train = meta[meta["split"] == "train"]
    unfiltered_path = out / "norm_stats_unfiltered.json"
    if args.rebuild or not unfiltered_path.exists():
        unfiltered = norm_stats(out / "train", np.arange(len(train)))
        unfiltered_path.write_text(json.dumps(unfiltered, indent=2) + "\n")
    unfiltered = json.loads(unfiltered_path.read_text())
    stats = norm_stats(out / "train", np.flatnonzero(train["valid"].to_numpy()))
    (out / "norm_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    save_samples(out, meta, stats, out / "samples.png")

    print("\narrays:")
    total = 0
    for split in SPLITS:
        for k in ALL_ARRAYS:
            a = np.load(out / split / f"{k}.npy", mmap_mode="r")
            size = (out / split / f"{k}.npy").stat().st_size
            total += size
            print(f"  {split:>10}/{k:<7} {str(a.shape):>20} {str(a.dtype):>8} {size / 2**20:10.1f} MiB")
    print(f"  total .npy: {total / 2**30:.2f} GiB")

    inv = meta[~meta["valid"]]
    print(f"\ninvalid patches (> {DARK_MAX_FRAC:.0%} of pixels <= {DARK_VALUE} in any of B04, B03, B02):")
    print(pd.DataFrame({"invalid": inv["split"].value_counts(), "total": meta["split"].value_counts()})
          .reindex(SPLITS).assign(frac=lambda d: (d["invalid"] / d["total"]).round(4)).to_string())
    print("\ntop 5 tiles among invalid patches:")
    print(inv["tile"].value_counts().head(5).to_string())
    print("\ntop 5 months among invalid patches:")
    print(pd.to_datetime(inv["date"]).dt.to_period("M").value_counts().head(5).to_string())

    print("\nseason x split:")
    print(pd.crosstab(meta["season"], meta["split"]).to_string())
    print("\nlabel counts per split (patches carrying each class):")
    lab = pd.DataFrame({s: np.load(out / s / "labels.npy").sum(axis=0) for s in SPLITS}, index=CLASSES_19)
    print(lab.to_string())
    print_stats(f"norm stats, unfiltered (all {len(train):,} train patches)", unfiltered)
    print_stats(f"norm stats (valid train patches only, {int(train['valid'].sum()):,})", stats)
    print(f"\nwrote {out}/meta.parquet, labels.json, norm_stats.json, norm_stats_unfiltered.json, samples.png")


if __name__ == "__main__":
    main()
