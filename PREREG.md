# Pre-registration

Written and committed before any training or evaluation. Changes after this commit go in the Deviations section at the bottom with a date and reason.

## Question

From Sentinel-1 SAR alone: is it better to translate SAR to optical and read it with CLIP (route 1), or to train a SAR encoder straight into CLIP's image embedding space (route 2)? And when can a translated image be trusted?

## Prior work (checked 27 Nov 2026)

Already done, so cited and not claimed:
- CLIP embedding distillation into a satellite encoder with an MSE loss: Zavras et al., Mind the Modality Gap (arXiv 2402.09816). Sentinel-2 only, no SAR.
- SAR student trained from a frozen optical teacher: OSCAR (arXiv 2601.06835). DINOv3 teacher, supervised eval only, no zero-shot or text.
- SAR-text embedding models: CLOSP (arXiv 2507.10403), DOFA-CLIP (arXiv 2503.06312), SARCLIP (Wang et al.).
- Judging SAR-to-optical translation by land-cover performance: Translation-Classification Loss (CVIU 2025), Seg-CycleGAN (arXiv 2408.05777).
- Ensemble uncertainty with SAR input: UnCRtainTS (Ebel et al., CVPRW 2023), for cloud removal. Confidence maps in SAR-to-optical: C-DiffSET (arXiv 2411.10788), OSCAR. OSCAR does not test its map against actual errors.

What this project adds, as far as our search goes:
1. Same data, same split, same frozen CLIP text space, both routes label-free, both 3-member ensembles. A direct comparison.
2. A check of whether pix2pix ensemble disagreement actually marks wrong pixels (AUROC, calibration).
3. Whether PSNR/SSIM track semantic preservation on reBEN.

## Data

- reBEN / BigEarthNet v2.0 (Clasen et al., IGARSS 2025; Zenodo 10891137; CDLA-Permissive-1.0). Snow/cloud flagged patches excluded, as in the official metadata.
- Subset: Copernicus-Bench reBEN S1+S2 "10%" files (HF wangyi111/Copernicus-Bench, l2_bigearthnet_s1s2). Train 23,787, val 12,234, test 11,982, total 48,003. Checked: all patches are in reBEN metadata.parquet with the same split and labels, and all have S1 and S2 files.
- Format as shipped: S2 is 12 bands, uint16, 60x60 at 20 m. S1 is 2 bands, float32 dB, 120x120 at 10 m. The dataset card says 120x120 for S2; the files are 60x60.
- Band order, from Copernicus-Bench's senbench_benv2_wrapper.py: S1 channels are VV, VH. S2 channels 1-3 (0-based) are B02, B03, B04. Other S2 bands not used.
- Split: official reBEN split. It is spatial inside each tile: outer frame train, inner frame val, centre square test. Checked that no (tile, row, col) is in two splits; train and test are at least 10 grid cells apart.
- Labels: 19-class CORINE multi-labels, torchgeo order.
- Quality filter, same rule in every split: a patch is invalid if more than half its pixels are <= 1 in any RGB band (clipped values; about 250 train patches, mostly tile 34VDN in September). Invalid patches are left out of training and evaluation. Unflagged patches that look snowy are kept.
- Test set is used once, for the final numbers.

## Preprocessing

- Everything on a 20 m, 60x60 grid so all routes see the same SAR. S1 is multi-looked 2x2 in linear power (dB to linear, 2x2 mean, back to dB). The 10 m S1 is only used in one exploratory route 2 run.
- S2 RGB is B04, B03, B02. S1 is VV, VH in dB, plus VV-VH as a third channel where 3 channels are needed.
- Each band clipped to train p1/p99 (valid patches only) and scaled to [0, 1].
- pix2pix runs at 64x64 (reflect pad 2 px) and outputs are cropped back to 60x60 for all metrics. CLIP and ViT-S get 60 to 224 bicubic.
- CLIP on raw SAR gets the false colour (VV, VH, VV-VH) as RGB.

## Models

- CLIP: OpenAI ViT-L/14 via open_clip, frozen. Prompt "a satellite image of {class name}." with the 19 class names. No prompt tuning. A remote sensing CLIP may be added, reported as exploratory.
- Route 1: pix2pix. U-Net with 6 downsampling blocks for 64x64, PatchGAN with 2 strided layers (34 px receptive field), L1 weight 100, Adam 2e-4 with betas (0.5, 0.999), batch 16, 60 epochs (30 constant, 30 linear decay), last checkpoint. Seeds 0, 1, 2. Translation is the ensemble mean. Uncertainty is the per-pixel std across members, averaged over RGB.
- Route 2: timm vit_small_patch16_224, ImageNet init, 3-channel SAR input, linear head to 768-d. Loss is 1 - cosine to the frozen CLIP embedding of the paired optical image. AdamW 3e-4, weight decay 0.05, batch 128, 30 epochs, cosine schedule, no augmentation, last checkpoint, no labels used. Seeds 0, 1, 2. Ensemble embedding is the L2-normalised mean.

## Inputs compared on test

- (a) CLIP on raw SAR
- (b) CLIP on route 1 translation
- (c) route 2 encoder
- (d) CLIP on real optical, the upper bound

## Metrics

- Zero-shot classification: sample-wise mAP (rank the 19 labels per image).
- Text to image retrieval: class-wise AP (rank images per class prompt), macro average over classes present in test, plus R-precision.
- Translation: PSNR, SSIM, LPIPS (AlexNet) between ensemble mean and real RGB.
- Semantic fidelity per patch: cosine between CLIP embeddings of translated and real optical (primary). Sample-wise AP of CLIP on the translation (secondary).
- Stats: paired bootstrap over test patches, 10,000 resamples, 95% CI of differences.

## Hypotheses and decision rules

- H1: across test patches, |Spearman rho| between PSNR and semantic fidelity is < 0.3, and the same for SSIM. Supported only if both hold. LPIPS reported but not part of the rule.
- H2: per-pixel ensemble std flags wrong pixels with AUROC >= 0.75. A pixel is wrong if the ensemble mean absolute error (mean over RGB, [0, 1] scale) is above the 75th percentile of per-pixel error on the validation set. AUROC on 2M test pixels sampled with seed 0; CI by bootstrap over patches (1,000 resamples). Supported if the point estimate is >= 0.75. Calibration reported descriptively: Spearman(std, error) and error by std decile.
- H3: sample-wise mAP ordering (a) < (b) < (d). Supported if both paired bootstrap CIs exclude 0 in that direction.
- H4: (c) > (b) on sample-wise mAP and on class-wise retrieval AP. Supported if both CIs exclude 0 in that direction. Partially supported if only one does.

## Secondary and exploratory (not hypothesis tests)

- Failure analysis for (b), (c), (d) by class (water, urban, arable, forest) and by season (DJF/MAM/JJA/SON from acquisition date). reBEN has no mountain label; Austria, Switzerland and Kosovo are used as a rough proxy.
- Ablation: route 2 on 25, 50 and 100% of train (seed 0). ViT-Tiny vs ViT-S if time allows.
- Single ensemble members vs the ensemble, both routes.

## Scope

One dataset (reBEN, Europe, Jun 2017 to May 2018), a 48k-pair subset at 20 m (60 px patches, low resolution for CLIP, stated as a limitation), one CLIP model, three seeds per route. Not covered: diffusion translation, fine-tuning a large VLM.

## Deviations

- 27 Nov, before any run: pix2pix details not specified above are fixed as in the original pix2pix: vanilla (BCE) GAN loss, dropout 0.5 in the 3 innermost decoder blocks, BatchNorm, N(0, 0.02) init. No data augmentation.
