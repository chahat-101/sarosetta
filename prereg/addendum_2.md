# Addendum 2: linear probes and spectral fidelity

Written after the H1-H4 test results were known (H1: rho(PSNR, fidelity) = 0.117, rho(SSIM, fidelity) = 0.050) and before any of the analyses below were run. H1-H6 and their rules are unchanged. This file is committed before any probe is trained and before any spectrum is computed.

## H7: linear probe

Question: does route 2 still beat translate-then-CLIP when a supervised linear classifier reads the embeddings, instead of CLIP's text prompts?

Inputs (frozen embeddings, L2-normalised): (a) CLIP on raw SAR, (b) CLIP on the pix2pix translation, (c) the route-2 ensemble, (d) CLIP on real optical, (e) CLIP on the diffusion translation (if diffusion finished).

Training split for the probe: the validation split, not train. Reason: pix2pix, route 2 and the diffusion model were trained on the train split, so their train-split outputs are in-sample and look better than their test outputs. A probe fitted on them would see a shift at test time that (a) and (d) do not have. The validation split is unseen by every model.

- Probe data: all valid validation patches (12,086). For (e), the diffusion model is sampled on the validation patches not already sampled, with the same settings and seeds as in addendum 1.
- Probe: scikit-learn LogisticRegression, one-vs-rest over the 19 classes, L2 penalty, lbfgs, max_iter 2000, features standardised with a scaler fitted on the probe data.
- C chosen from {0.01, 0.1, 1, 10} by 5-fold cross-validation on the probe data (KFold, shuffle, random_state 0), maximising macro class-wise AP. The probe is then refitted on all probe data with that C. One C per input.
- Test: all valid test patches.
- Metrics: macro class-wise AP over classes present in test (primary), sample-wise mAP and per-class AP (secondary). The label-frequency prior is reported as a baseline.

Decision rule:
- H7: macro AP of the probe on (c) minus macro AP of the probe on (b), paired bootstrap over test patches, 10,000 resamples, seed 0, macro AP recomputed per resample. Supported if the 95% CI is above 0.
- Exploratory: the gap (d) - (c) under probing, and (e) vs (b), with the same bootstrap.

## H8: spectral fidelity

Question: does a frequency-domain error track semantic fidelity better than PSNR and SSIM?

Spectra, per test patch and per RGB band, on 60x60 images in [0, 1]:
1. Subtract the band mean.
2. Multiply by a 2D Hann window.
3. FFT, power = |F|^2.
4. Radially average over integer radius r = 1..30 cycles per patch (r = 0 excluded), using r = round(sqrt(kx^2 + ky^2)).
5. log10(power + 1e-12).

Spectral error of a translation for one patch: the mean over the 3 bands and over r = 1..30 of |log P_translation(r) - log P_optical(r)|. Frequency bands for reporting: low r = 1-5, mid r = 6-15, high r = 16-30.

Semantic fidelity is as in the main study: the cosine between CLIP embeddings of the translation and of the real optical image.

Decision rule (primary translator: the pix2pix ensemble mean):
- H8: across valid test patches, compute rho_spec = Spearman(spectral error, fidelity), and rho_PSNR, rho_SSIM as in H1. Paired bootstrap over patches, 1,000 resamples, seed 0, of |rho_spec| - |rho_PSNR| and of |rho_spec| - |rho_SSIM|. Supported if both 95% CIs are above 0. Partially supported if one is.
- Secondary: the same for the diffusion mean, if it exists.

Descriptive (not a test): for each translator, the mean over test patches of log P_translation(r) - log P_optical(r) per r, with a 1,000-resample bootstrap band, and the low/mid/high band averages. Positive at high r means the translator produces more fine detail than the real image; negative means it is too smooth. One figure: this curve for pix2pix and diffusion, with a zero line.

## Exploratory: route 2 with a Fourier branch

Only if H7 and H8 are done first. One run, seed 0, labelled exploratory in the paper.

- Same as route 2 (ViT-S/16, ImageNet init, same input, loss, optimiser, 30 epochs, 5,520 steps), plus a second branch: log1p of the centred FFT magnitude of VV and VH (2 channels, 60x60), through 3 conv layers (32, 64, 128 channels, 3x3, stride 2, ReLU) and global average pooling. Its 128-d output is concatenated with the ViT's 384-d CLS token before the linear head to 768.
- Evaluated zero-shot like (c), compared with route-2 seed 0, with the paired bootstrap. No decision rule.

Anything not run is reported as not done.

## Deviations

None yet.
