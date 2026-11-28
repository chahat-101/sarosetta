# Addendum: diffusion translation

Written 28 Nov 2026, after the H1-H4 test results were known. H2's result (ensemble disagreement AUROC 0.711) and the patch-level result (0.495) were known when H6 was set. H1-H4 and their results are unchanged. This addendum is committed before any diffusion training or sampling.

## Why

Diffusion was out of scope in the original plan. It is added because SAR-to-optical with generative models is a main use case, and because a diffusion model gives a second, sample-based uncertainty estimate to compare with ensemble disagreement.

## Model

- Conditional DDPM in pixel space, Palette/SR3 style. Patches are 60x60 at 20 m, so a pixel-space model at 64x64 fits the data. Latent models built for 512 px images (SD 1.5, ControlNet) would need 8x upsampling of a 60 px patch, so they are not used.
- Input: noisy RGB (3 ch) concatenated with SAR VV, VH (2 ch). Same preprocessing as pix2pix: train p1/p99 clip, scaled to [-1, 1], reflect pad 60 to 64. Outputs cropped back to 60x60 for all metrics.
- Same train split and invalid-patch rule as pix2pix. No augmentation.
- U-Net: diffusers UNet2DModel, block channels (128, 256, 256, 512), 2 res blocks per level, self-attention at 16x16 and 8x8. Fallback, used only if the benchmark below runs at less than 2.5 it/s: channels (96, 192, 192, 384).
- Noise: 1000 steps, cosine schedule, epsilon prediction, plain MSE loss.
- Training: AdamW lr 1e-4, no weight decay, 1,000 warmup steps then constant, batch 64, bf16 autocast, grad clip 1.0, EMA decay 0.9999. EMA weights from the last step are used. No checkpoint selection. Seed 0.
- Length: N steps, where N = (measured it/s over 200 benchmark steps) x 36,000 s, rounded down to the nearest 10,000 and capped at 200,000. N recorded here before launch: 70,000 (benchmark it/s: 2.11).

## Sampling

- DDIM, 50 steps, eta = 0. 4 samples per patch. Sample k (k = 0..3) uses torch seed 1000 + k for its initial noise, in fixed patch order.
- Translation = mean of the 4 samples, clipped to [0, 1]. Uncertainty = per-pixel std across the 4 samples, averaged over RGB.
- Test: every valid test patch, if a 256-patch timing run projects to under 2 h. Otherwise a fixed subset of 6,000 valid test patches drawn with numpy RandomState(0). Comparisons with pix2pix use the same patches.
- Validation: a fixed subset of 3,000 valid validation patches drawn with RandomState(0), used only to set the H6 thresholds.

## Metrics

Same code as the main study: PSNR, SSIM, LPIPS (AlexNet), CLIP ViT-L/14 zero-shot sample-wise mAP and class-wise retrieval AP with the same prompts. The label-frequency prior, the constant-centroid baseline and chance are reported next to every input.

## Hypotheses and decision rules

- H5: on the same test patches, the diffusion translation beats the pix2pix ensemble mean on (a) LPIPS (lower) and (b) CLIP zero-shot sample-wise mAP (higher). Paired bootstrap over patches, 10,000 resamples, seed 0, same code as H3/H4. Each part is supported if its 95% CI of the difference excludes 0 in the predicted direction. H5 is supported if both parts hold, and partially supported if one does.
- H6: (a) each method flags its own wrong pixels. Diffusion: a pixel is wrong if the error of the diffusion mean is above the 75th percentile of that error on the validation subset; the score is diffusion std. Ensemble: as in H2. Both AUROCs use the same 2,000,000 test pixels sampled with seed 0. The difference AUROC(diffusion) - AUROC(ensemble) gets a paired bootstrap over patches (1,000 resamples, as in H2). Supported if the CI is above 0. (b) Patch-level: the AUROC of the patch mean of diffusion std for flagging the bottom quartile of diffusion semantic fidelity (CLIP cosine between the diffusion translation and real optical), with the quartile threshold from the validation subset. Supported if the 1,000-resample CI lower bound is above 0.5. H6 is supported if both parts hold, and partially supported if one does.

## Secondary (not hypothesis tests)

- A single sample (k = 0) as the translation, on LPIPS and mAP. Averaging samples can blur them, so this is reported alongside the mean.
- Retrieval AP, PSNR, SSIM.
- Seasonal breakdown (DJF/MAM/JJA/SON): does diffusion also drop in winter?

## Time box

If diffusion is not trained and evaluated by Mon 30 Nov 2026, 23:59 IST, whatever exists is reported as it stands, and H5/H6 are marked not tested.

## Deviations

None yet.
