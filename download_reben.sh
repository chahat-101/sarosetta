#!/usr/bin/env bash
# Download BigEarthNet v2.0 (reBEN) from Zenodo record 10891137 and verify md5.
# usage: ./download_reben.sh [dest_dir]   (resumable: just re-run)
set -u
DEST=${1:-$HOME/data/reben}
mkdir -p "$DEST" && cd "$DEST"
BASE="https://zenodo.org/records/10891137/files"
for f in metadata.parquet metadata_for_patches_with_snow_cloud_or_shadow.parquet \
         BigEarthNet-S1.tar.zst BigEarthNet-S2.tar.zst; do
  echo "$(date) start $f"
  wget -c --tries=30 --waitretry=30 --read-timeout=120 -O "$f" "$BASE/$f?download=1"
done
cat > md5.txt <<'M'
55687065e77b6d0b0f1ff604a6e7b49c  metadata.parquet
fe31856f4986d446c9468b59d6387c91  metadata_for_patches_with_snow_cloud_or_shadow.parquet
a55eaa2cdf6a917e296bd6601ec1e348  BigEarthNet-S1.tar.zst
2245ed2d1a93f6ce637d839bc856396e  BigEarthNet-S2.tar.zst
M
md5sum -c md5.txt | tee md5_check.log
echo "$(date) done"
