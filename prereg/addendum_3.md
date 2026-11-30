# Addendum 3: Copernicus-Bench BigEarthNet-S1 benchmark

Written after the results of H1-H8 were known and after reading the Copernicus-Bench paper and code, before any run below. Committed before any benchmark feature is computed and before the improvement run is trained.

## Source of the protocol

Wang et al., "Towards a Unified Copernicus Foundation Model for Earth Vision", ICCV 2025 (arXiv:2503.11849), Table 4 and Appendix C.4, and the code at github.com/zhu-xlab/Copernicus-FM (Copernicus-Bench). Where the paper and the code differ, the code is followed.

## Data

- The Copernicus-Bench BigEarthNet 5% split: 11,894 train / 6,117 val / 5,991 test, all patches, no quality filter (the benchmark uses none). Patch ids and labels from `metadata-5%.parquet`, which we checked matches reBEN's split and labels; the metric does not depend on class order.
- Sentinel-1 only. The 5% test patches are inside our test split, so no encoder here has seen them. Our encoders were trained without labels on the train split of the 10% subset, which contains the 5% train patches. This in-domain pre-training is an advantage the published models do not have, and is stated next to every comparison.

## Protocol (frozen encoder + linear head, as in the Copernicus-Bench code)

- Encoder frozen. Features are the encoder output described below.
- Head: BatchNorm1d (affine=False, eps=1e-6) followed by a linear layer to 19 classes, weights trunc_normal std 0.01, no dropout.
- Loss: MultiLabelSoftMarginLoss.
- Optimiser: SGD, momentum 0, weight decay 1e-4, batch 64, 50 epochs.
- Schedule: OneCycleLR with max_lr = lr, cosine annealing, no warmup, stepped per batch, as in their `lightning_task.py`. If PyTorch rejects their warmup setting, a per-step cosine decay from lr with no warmup is used instead.
- Augmentation: random horizontal and vertical flips on train (p = 0.5 each), none on val/test. Since the encoder is frozen, features are computed once for the four flip variants of each train patch, and each epoch draws one variant per patch with the run's seed.
- Learning rate: grid {0.01, 0.1, 1, 10} (the paper's SGD pool). The lr is chosen by the best validation score of seed 0; seeds 0, 1, 2 then run at that lr.
- Checkpoint: the epoch with the best validation micro mAP; the test score is taken at that epoch.
- Metric: torchmetrics `multilabel_average_precision(sigmoid(logits), target, num_labels=19, average="micro") * 100`, as in their `util/misc.py`.
- Reported: mean and standard deviation over the three seeds, as in their Table 4.

## Inputs

Each encoder gets its own preprocessing, the one it was trained with: S1 multi-looked to 20 m, VV, VH and VV-VH in dB, clipped to our train p1/p99, scaled to [0, 1], resized to 224 bicubic, ImageNet mean/std.

- Primary: the route-2 ensemble, the L2-normalised mean of the 768-d outputs of seeds 0, 1, 2.
- Secondary: route-2 seed 0 alone (a single encoder, like the published models), and the 10 m route-2 run (seed 0), whose input resolution matches the benchmark's.

## Published reference (BigEarthNet-S1, micro mAP, Table 4)

Supervised ViT-S/16 71.5, Supervised ViT-B/16 70.6, Random ViT-B/16 63.8, SoftCon ViT-B/14 78.7, CROMA ViT-B/8 70.8, DOFA ViT-B/16 70.5, Copernicus-FM ViT-B/16 77.9.

## H9

The route-2 ensemble is at or above the published range of pretrained frozen encoders. The lower end of that range is DOFA at 70.5.

- Statistic: the test micro mAP averaged over the three seeds.
- CI: bootstrap over test patches, 10,000 resamples, seed 0, recomputing the three runs' micro mAP and their mean per resample.
- Decision: supported if the 95% CI lower bound is at or above 70.5.
- Descriptive, not a test: whether the lower bound is above 78.7 (SoftCon, the best published).
- The published numbers carry run-to-run standard deviations, not test-set CIs, so the comparison is against their point values.

## Improvement run (pre-declared, reported whatever it scores)

Route 2 with a ViT-B/16 encoder: timm `vit_base_patch16_224`, ImageNet init, everything else as the main route-2 recipe (same input, cosine loss to the frozen CLIP ViT-L/14 optical embedding, AdamW 3e-4, weight decay 0.05, batch 128, 30 epochs, cosine schedule, no augmentation, last checkpoint, no labels), seed 0. Evaluated zero-shot like (c) and under the benchmark protocol above. No decision rule.

## Deviations

None yet.
