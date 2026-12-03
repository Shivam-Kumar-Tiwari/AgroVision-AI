# AgroVision AI optimized FULL Custom CNN

The [model license notice](FULL-CUSTOM-CNN-MODEL-LICENSE.md) and [image and checkpoint provenance](MODEL_PROVENANCE.md) describe the approved browser ONNX artifact.

## Model and data

- Maintainer: Shivam Kumar.
- Experiment: `full-63a0a0dd0ce760a2`. The four-block CNN was trained from scratch and the checkpoint at epoch 23 was selected on validation before held-out testing. The architecture uses 32, 64, 128 and 256 filters. It uses no pretrained ImageNet parameters.
- Input: one EXIF orientation-corrected image, RGB at 224 × 224 after Pillow bilinear resizing. The exported Keras model embeds its RGB scaling and outputs 38 float32 softmax scores. Use the frozen class order shipped with the corresponding model.
- Data: the original PlantVillage color images from the exact Kaggle mirror, after pixel deduplication and source grouping where identifiers were available. The FULL split has 37,352 training, 8,435 validation and 8,497 test images across 14 crop species and 38 crop-condition classes.

| Held-out evaluation | Result |
| --- | ---: |
| FULL test accuracy | 98.27% |
| FULL macro F1 | 98.00% |
| FULL weighted F1 | 98.27% |
| Shared 1,686-image QUICK/FULL test accuracy | 98.28% |
| Matched Windows CPU median / p95, including preprocessing | 26.01 / 27.18 ms |
| Original Keras artifact size | 4.99 MB |

These scores describe the audited PlantVillage benchmark. The measured CPU timing uses the local Windows benchmark protocol. Cloud or browser timing requires measurement on the deployed implementation.

## Attribution and intended use

AgroVision AI optimized FULL Custom CNN by Shivam Kumar. Trained from scratch using the original color images from **PlantVillage**, released by David P. Hughes and Marcel Salathé, and the benchmark documented by Sharada P. Mohanty, David P. Hughes and Marcel Salathé. The project used the `abdallahalidev/plantvillage-dataset` Kaggle mirror and applied duplicate removal, leaf-group-aware splitting, resizing and training augmentation. [Original release](https://arxiv.org/abs/1511.08060) · [Dataset release](https://huggingface.co/datasets/mohanty/PlantVillage) · [Benchmark paper](https://doi.org/10.3389/fpls.2016.01419) · [Exact Kaggle mirror](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

The intended service is a free, non-commercial academic research and educational demonstration. This describes the service and is separate from the [CC BY-SA 3.0 Unported model license](https://creativecommons.org/licenses/by-sa/3.0/). Predictions describe the known PlantVillage labels. Unfamiliar crops, field backgrounds, lighting and conditions can reduce accuracy. Scores are uncalibrated and the classifier has no independent field validation.

## Frozen identifiers

| File or record | SHA-256 |
| --- | --- |
| Private source `model.keras` | `605c1a0041570418aa047e07e4c939ca53801972fb8954fd1b2e92023805c7c3` |
| Approved `full-63a0a0dd0ce760a2-custom_cnn.onnx` | `bd04b48846885cb64e8ee7a329192438042769a3546ee2795d8d96e160bcb8ad` |
| `class_names.json` | `67891314fecb9910b6499f71fba279e959d828983e6ca0274bb3d6d134b3bbeb` |
| FULL split manifest | `63a0a0dd0ce760a2a4ea12253d41a8fc35d47464b4d18d061d53552434956f81` |

## Browser conversion verification

The 4,846,977-byte ONNX conversion was evaluated without retraining on a local parity fixture of 114 held-out images, three per class. Given identical input tensors, ONNX Runtime CPU matched the Keras export's top-1 and ordered top-three classes on all 114 images. Its maximum absolute class probability difference was `7.16e-7` (rounded up). A local Edge WebAssembly run with browser image decoding matched top-1 on 114 of 114 images and the ordered top three on 112 of 114, with a maximum absolute class probability difference of `0.00436`. These are local conversion checks on a representative subset. The larger Keras benchmark above reports the official held-out results.
