#!/usr/bin/env python3
"""Inspect reBEN (BigEarthNet v2.0) metadata parquet files.

usage: python inspect_metadata.py [data_dir]   (default: ~/data/reben)

Only reads the two metadata parquet files; never touches the .tar.zst archives.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "~/data/reben").expanduser()
META = DATA_DIR / "metadata.parquet"
FLAGGED = DATA_DIR / "metadata_for_patches_with_snow_cloud_or_shadow.parquet"
FLAG_COLS = ["contains_seasonal_snow", "contains_cloud_or_shadow"]
SPLITS = ["train", "validation", "test"]
SPLIT_COLORS = {"train": "#4C72B0", "validation": "#DD8452", "test": "#55A868"}
SPLIT_MAP_PNG = Path(__file__).resolve().parent / "split_map.png"
FAILURES = []  # split-check failures are collected and raised at the end so the full report still prints

# S2 patch ids look like S2A_MSIL2A_20170613T101031_N9999_R022_T34VER_26_57; the last two fields are row, col
PATCH_RE = (r"^S2[AB]_MSIL2A_(?P<date>\d{8})T\d{6}_N\d{4}_R\d{3}_T(?P<tile>\d{2}[A-Z]{3})"
            r"_(?P<row>\d+)_(?P<col>\d+)$")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.max_rows", None)


def header(title):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def add_derived(df):
    parts = df["patch_id"].str.extract(PATCH_RE)
    bad = parts["tile"].isna()
    if bad.any():
        raise ValueError(f"{bad.sum()} patch_ids don't match the expected pattern, e.g. {df.loc[bad, 'patch_id'].iloc[0]}")
    df = df.copy()
    df["tile"] = parts["tile"]
    df["row"] = parts["row"].astype(int)
    df["col"] = parts["col"].astype(int)
    df["month"] = pd.to_datetime(parts["date"], format="%Y%m%d").dt.to_period("M")
    return df


def describe(name, df):
    header(f"{name}: columns, dtypes, 3 sample rows  ({len(df):,} rows)")
    print(df.dtypes.to_string())
    print()
    print(df.sample(3, random_state=0).to_string())


def split_counts(name, df):
    header(f"{name}: patch counts per split")
    c = df["split"].value_counts()
    print(pd.DataFrame({"patches": c, "frac": (c / c.sum()).round(4)}).to_string())
    print(f"total: {c.sum():,}")


def countries_tiles(name, df):
    header(f"{name}: countries and S2 tiles per split")
    print(pd.crosstab(df["country"], df["split"], margins=True, margins_name="total").to_string())
    print()
    tiles = df.groupby("split")["tile"].agg(lambda s: sorted(s.unique()))
    for split, ts in tiles.items():
        print(f"{split}: {len(ts)} tiles\n  {' '.join(ts)}")
    n_splits = df.groupby("tile")["split"].nunique().value_counts().sort_index()
    print("\ntiles by number of splits they contain (expected: reBEN splits within each tile):")
    print(n_splits.rename_axis("n_splits").rename("tiles").to_string())


def label_freqs(name, df):
    header(f"{name}: label frequencies per split (patches carrying each label)")
    ex = df[["split", "labels"]].explode("labels")
    t = pd.crosstab(ex["labels"], ex["split"])
    t["total"] = t.sum(axis=1)
    t = t.sort_values("total", ascending=False)
    n = df["split"].value_counts()
    for s in n.index:
        t[f"{s}_frac"] = (t[s] / n[s]).round(4)
    print(t.to_string())
    nl = df["labels"].str.len()
    print(f"\nlabels per patch: mean {nl.mean():.2f}, min {nl.min()}, max {nl.max()}, empty {(nl == 0).sum()}")


def month_counts(name, df):
    header(f"{name}: patch counts per acquisition month")
    t = pd.crosstab(df["month"], df["split"], margins=True, margins_name="total")
    print(t.to_string())


def flag_counts(name, df):
    header(f"{name}: snow / cloud-or-shadow flags by split")
    any_flag = df[FLAG_COLS].any(axis=1)
    g = df.assign(any_flag=any_flag, both=df[FLAG_COLS].all(axis=1)).groupby("split")
    t = g[FLAG_COLS + ["any_flag", "both"]].sum()
    t.insert(0, "patches", g.size())
    t.loc["total"] = t.sum()
    print(t.astype(int).to_string())


def main():
    meta = add_derived(pd.read_parquet(META))
    flagged = add_derived(pd.read_parquet(FLAGGED))

    for name, df in [("metadata.parquet", meta), ("snow/cloud/shadow parquet", flagged)]:
        describe(name, df)

    for name, df in [("metadata.parquet", meta), ("snow/cloud/shadow parquet", flagged)]:
        split_counts(name, df)
        countries_tiles(name, df)
        label_freqs(name, df)
        month_counts(name, df)
        flag_counts(name, df)

    header("cross-file checks")
    overlap = set(meta["patch_id"]) & set(flagged["patch_id"])
    print(f"patch_ids in both files: {len(overlap):,}")

    cols = ["tile", "row", "col", "split"]
    both = pd.concat([meta[cols], flagged[cols]], ignore_index=True)
    locs = location_check(both)
    dists = train_test_distance(locs)
    split_map(locs, dists)

    assert not FAILURES, "split checks failed:\n  " + "\n  ".join(FAILURES)


def location_check(both):
    """Every (tile, row, col) must carry the same split at every acquisition date (both files combined)."""
    header("split check: one split per (tile, row, col) location, across all dates and both files")
    g = both.groupby(["tile", "row", "col"])
    per_loc = g["split"].nunique()
    print(f"patches: {len(both):,}   unique locations: {len(per_loc):,}   tiles: {both['tile'].nunique()}")
    print(f"patches per location: {g.size().value_counts().sort_index().to_dict()}")
    bad = per_loc[per_loc > 1]
    if bad.empty:
        print(f"OK: all {len(per_loc):,} locations have exactly one split")
    else:
        msg = f"{len(bad):,} of {len(per_loc):,} locations have more than one split"
        print(f"FAIL: {msg}; first few:")
        print(both.set_index(["tile", "row", "col"]).loc[bad.index[:10]].reset_index()
              .groupby(["tile", "row", "col"])["split"].agg(lambda s: sorted(set(s))).to_string())
        FAILURES.append(msg)
    # one row per location; on conflict this keeps the first split seen, which only affects the plots/distances
    locs = g["split"].first().reset_index()
    print("\nunique locations per split:")
    print(locs["split"].value_counts().reindex(SPLITS).to_string())
    return locs


def min_chebyshev(a, b, chunk=512):
    """Minimum Chebyshev distance between any point in a (n,2) and any point in b (m,2)."""
    best = np.inf
    for i in range(0, len(b), chunk):
        d = np.abs(a[:, None, :] - b[None, i:i + chunk, :]).max(axis=2).min()
        best = min(best, d)
    return int(best)


def train_test_distance(locs):
    header("split check: min Chebyshev grid distance between any train and any test patch, per tile")
    rows = []
    for tile, t in locs.groupby("tile"):
        xy = {s: t.loc[t["split"] == s, ["row", "col"]].to_numpy() for s in SPLITS}
        d = min_chebyshev(xy["train"], xy["test"]) if len(xy["train"]) and len(xy["test"]) else np.nan
        rows.append({"tile": tile, **{s: len(xy[s]) for s in SPLITS}, "train_test_dist": d})
    dists = pd.DataFrame(rows).set_index("tile")
    print(dists.to_string())
    d = dists["train_test_dist"].dropna()
    print(f"\ntiles with both train and test: {len(d)} of {len(dists)}")
    print(f"min train-test distance over tiles:    {d.min():.0f}")
    print(f"median train-test distance over tiles: {d.median():.1f}")
    print(f"distribution: {d.astype(int).value_counts().sort_index().to_dict()}")
    if (d < 1).any():  # distance 0 would mean a location is both train and test
        msg = f"{(d < 1).sum()} tiles have a train and a test patch at the same location"
        print(f"FAIL: {msg}")
        FAILURES.append(msg)
    return dists


def split_map(locs, dists, n_tiles=4):
    """Plot row/col coloured by split for the 3 most-populated tiles plus the tile with the closest train/test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    counts = locs["tile"].value_counts()
    tiles = list(counts.index[: n_tiles - 1])
    closest = dists["train_test_dist"].dropna().sort_values().index
    tiles.append(next(t for t in list(closest) + list(counts.index) if t not in tiles))

    fig, axes = plt.subplots(1, n_tiles, figsize=(5 * n_tiles, 5.4))
    cmap = ListedColormap([SPLIT_COLORS[s] for s in SPLITS])
    for ax, tile in zip(axes, tiles):
        t = locs[locs["tile"] == tile]
        grid = np.full((t["row"].max() + 1, t["col"].max() + 1), np.nan)
        grid[t["row"], t["col"]] = t["split"].map({s: i for i, s in enumerate(SPLITS)})
        ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-0.5, vmax=2.5, interpolation="nearest")
        ax.set_title(f"{tile}  ({len(t):,} locations, train-test dist {dists.loc[tile, 'train_test_dist']:.0f})")
        ax.set_xlabel("col")
        ax.set_ylabel("row")
    fig.legend(handles=[Patch(color=SPLIT_COLORS[s], label=s) for s in SPLITS], loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(SPLIT_MAP_PNG, dpi=110)
    plt.close(fig)
    print(f"\nsaved {SPLIT_MAP_PNG} for tiles {', '.join(tiles)}")


if __name__ == "__main__":
    main()
