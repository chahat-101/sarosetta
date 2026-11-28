#!/usr/bin/env bash
# Diffusion translation (prereg/addendum_diffusion.md), end to end:
#   1. train to N steps (fallback UNet, batch 64, seed 0)
#   2. save the final EMA weights as ema_final.pt (done by the trainer)
#   3. sample with the EMA weights: the 3,000-patch validation subset
#      (RandomState(0)) and all valid test patches; DDIM 50 steps, eta 0,
#      4 samples per patch, seeds 1000+k, per the addendum
#   4. sync ~/ckpt/diffusion to the bucket and the diffusion_* translations
#      to gs://sarosetta-chahat/translations/
#   5. power off
#
# N follows the addendum rule: N = floor(benchmark it/s x 36,000 s, 10,000),
# capped at 200,000. Benchmark on this L4: main UNet (128,256,256,512)
# 1.52 it/s < 2.5 it/s, so the addendum fallback UNet (96,192,192,384)
# applies; fallback benchmark 2.11 it/s -> N = 70,000 (recorded in the
# addendum). Projected: training 9.2 h, sampling 0.45 h (val) + 1.74 h
# (test) = ~11.4 h before poweroff.
#
# The trainer copies last.pt to the bucket after every 30-minute save, so a
# crash loses at most 30 minutes; re-run this script to resume training and
# redo sampling. Sampling outputs land in ~/data/translations with a
# diffusion_ prefix, next to the pix2pix files.
set -uo pipefail
cd "$(dirname "$0")"
N=70000

echo "== diffusion training to N = $N steps (fallback UNet, batch 64, seed 0) =="
python3 train_diffusion.py --steps "$N" --unet fallback

if [ ! -f "$HOME/ckpt/diffusion/ema_final.pt" ]; then
  echo "ema_final.pt missing: training did not complete. NOT sampling, NOT syncing, NOT shutting down."
  echo "re-run this script to resume from ~/ckpt/diffusion/last.pt."
  exit 1
fi

echo "== sampling: validation subset (3,000, RandomState(0)) and all valid test patches =="
python3 train_diffusion.py --sample --sample-split validation --unet fallback
python3 train_diffusion.py --sample --sample-split test --unet fallback

TRANS="$HOME/data/translations"
MISSING=0
for f in diffusion_validation_idx diffusion_validation_samples diffusion_validation_mean \
         diffusion_validation_std diffusion_test_idx diffusion_test_samples \
         diffusion_test_mean diffusion_test_std; do
  [ -f "$TRANS/$f.npy" ] || { echo "INCOMPLETE: $TRANS/$f.npy"; MISSING=1; }
done
if [ "$MISSING" = 1 ]; then
  echo "sampling did not complete. NOT syncing and NOT shutting down. Re-run this script."
  exit 1
fi

echo "== syncing checkpoints and translations =="
gsutil -m rsync -r "$HOME/ckpt/diffusion" gs://sarosetta-chahat/ckpt/diffusion
# gsutil rsync takes directories, not wildcards, so the diffusion_* files use cp
gsutil -m cp "$TRANS"/diffusion_* gs://sarosetta-chahat/translations/

echo "== powering off in 5 minutes =="
sudo shutdown -h +5
