#!/usr/bin/env bash
# Route 2 (PREREG.md), all six runs, sequential, in this order:
#   main:        seeds 0, 1, 2 at frac 1.0, 20 m
#   ablation:    seed 0 at frac 0.5 (60 epochs) and 0.25 (120 epochs), 20 m
#   exploratory: seed 0 at 10 m (30 epochs, resize 120->224)
# Ablation runs keep total optimiser steps equal to the full run
# (30/frac epochs; 30 x 184 = 5,520 steps at frac 1.0), with the cosine
# schedule spanning the run's total steps.
# Each run auto-resumes from ~/ckpt/route2/{run}/last.pt, so this script can
# be re-run after a crash; completed runs just redo the final embedding export.
# When all six are complete: rsync checkpoints to GCS, then power off.
set -uo pipefail
cd "$(dirname "$0")"
PY=python3

RUNS=(
  "seed0_frac1.0_s1-20m"
  "seed1_frac1.0_s1-20m"
  "seed2_frac1.0_s1-20m"
  "seed0_frac0.5_s1-20m"
  "seed0_frac0.25_s1-20m"
  "seed0_frac1.0_s1-10m"
)

echo "== main: seeds 0 1 2, frac 1.0, 20m, 30 epochs =="
$PY train_sar_encoder.py --seed 0 --frac 1.0  --s1 20m
$PY train_sar_encoder.py --seed 1 --frac 1.0  --s1 20m
$PY train_sar_encoder.py --seed 2 --frac 1.0  --s1 20m

echo "== ablation: seed 0, frac 0.5 (60 epochs) and 0.25 (120 epochs), 20m =="
$PY train_sar_encoder.py --seed 0 --frac 0.5  --s1 20m --epochs 60
$PY train_sar_encoder.py --seed 0 --frac 0.25 --s1 20m --epochs 120

echo "== exploratory: seed 0, frac 1.0, 10m, 30 epochs =="
$PY train_sar_encoder.py --seed 0 --frac 1.0 --s1 10m

echo "== checking all runs completed =="
incomplete=0
for d in "${RUNS[@]}"; do
  if [ ! -f "$HOME/ckpt/route2/$d/validation.npy" ] || [ ! -f "$HOME/ckpt/route2/$d/test.npy" ]; then
    echo "INCOMPLETE: $d"
    incomplete=1
  fi
done
if [ "$incomplete" = 1 ]; then
  echo "not all runs finished; NOT syncing and NOT shutting down. Re-run this script to resume."
  exit 1
fi

echo "== all runs done; syncing checkpoints =="
gsutil -m rsync -r "$HOME/ckpt/route2" gs://sarosetta-chahat/ckpt/route2

echo "== powering off in 5 minutes =="
sudo shutdown -h +5
