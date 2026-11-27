#!/usr/bin/env bash
# Train pix2pix seeds 0, 1, 2 in parallel on the single GPU, wait for all
# three to finish, then upload the checkpoints and shut down.
#
# W&B logs OFFLINE to ~/ckpt/pix2pix/wandb (carried by the rsync below);
# push them later with `wandb sync ~/ckpt/pix2pix/wandb/wandb/offline-run-*`.
#
# Usage: nohup bash run_all_pix2pix.sh > run_all.log 2>&1 &
set -u
cd "$(dirname "$0")"

export WANDB_MODE=offline
export WANDB_DIR="$HOME/ckpt/pix2pix/wandb"
mkdir -p ~/ckpt/pix2pix "$WANDB_DIR"

pids=()
for s in 0 1 2; do
  echo "launching seed $s"
  PYTHONUNBUFFERED=1 python3 -u train_pix2pix.py --seed "$s" \
    > ~/ckpt/pix2pix/seed"$s".log 2>&1 &
  pids+=($!)
done

for i in 0 1 2; do
  wait "${pids[$i]}"
  echo "seed $i finished with exit code $?"
done

gcloud storage rsync -r ~/ckpt/pix2pix gs://sarosetta-chahat/ckpt/pix2pix
sudo shutdown -h +5
