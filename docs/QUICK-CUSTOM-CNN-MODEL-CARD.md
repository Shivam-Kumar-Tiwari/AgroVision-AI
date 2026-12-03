# Optimized QUICK Custom CNN

Shivam Kumar trained this four-block CNN from scratch on the original PlantVillage color images. The approved browser export represents the Phase 3 checkpoint `phase3-cb2e9a4687e2` in experiment `quick-57dd22e00b33561e`. The original archived baseline is a different model.

| Artifact | SHA-256 |
| --- | --- |
| Browser ONNX, 4,847,485 bytes | `a9d72b1ae07a6466a778d093b78e2f997b388d5746adb8fade1a2116e587c391` |
| Private original Keras reference | `dbcb2b586f07639c123da93ddc033f95bb84b5cfc7cec18e1458bfd437670e53` |
| Frozen QUICK manifest | `6c0d1b2d7118c60b68cfb2c473b502f681ad7f303ed18ab07cc453b8b76e9b63` |

The model accepts orientation-corrected 224 × 224 RGB pixels resized with scale-aware Pillow bilinear filtering. The ONNX conversion retains model-specific preprocessing and the original 38-class softmax order. On a shared 114-image panel, the native ONNX export and the original Keras checkpoint agreed on all top-1 and ordered top-three results. Both classified 104 of the 114 images correctly. The maximum absolute probability difference was 8.35e-7. The original QUICK held-out test recorded 93.36% accuracy and 93.48% macro F1 across 1,686 images.

## Model license and attribution

Shivam Kumar approved distribution of this exact ONNX conversion under [Creative Commons Attribution–ShareAlike 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/). Credit Shivam Kumar for the trained AgroVision AI QUICK CNN. Credit David P. Hughes and Marcel Salathé for the original PlantVillage color images, and Sharada P. Mohanty, David P. Hughes and Marcel Salathé for the published benchmark. This project used the Kaggle mirror, applied decoded RGB deduplication and leaf grouping, trained its own CNN, and converted that checkpoint from Keras to ONNX. [Original grant, page 7](https://arxiv.org/pdf/1511.08060#page=7) · [Benchmark](https://doi.org/10.3389/fpls.2016.01419) · [Kaggle mirror](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

Each of the 11,227 QUICK manifest rows matches its path, class, split and decoded RGB hash in FULL. The FULL audit checked the encoded file bytes against the original authors’ color archive. The Kaggle mirror separately displays CC BY-NC-SA 4.0. The release relies on the authors’ direct grant for the matching original images and their explicit terms for trained algorithms. The [provenance audit](MODEL_PROVENANCE.md) explains the mirror terms and implications of separate access agreements. MIT applies to original application source code. The ONNX license scope covers the approved QUICK artifact identified above.

AgroVision AI is an academic classifier for the supported PlantVillage labels. Controlled benchmark images do not establish accuracy on field photos.
