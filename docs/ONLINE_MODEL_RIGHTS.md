# Online model availability and rights

The public artifact set is pinned to the two scratch-trained Custom CNN exports that Shivam Kumar approved under CC BY-SA 3.0. [QUICK model card and notice](QUICK-CUSTOM-CNN-MODEL-CARD.md) · [FULL model card](FULL-CUSTOM-CNN-MODEL-CARD.md) · [FULL license notice](FULL-CUSTOM-CNN-MODEL-LICENSE.md)

## Transfer checkpoints

| Architecture | Checkpoint lineage | Public status |
| --- | --- | --- |
| MobileNetV2, both experiments | Keras Applications MobileNetV2 with ImageNet pretraining, followed by PlantVillage training | Public online use and downstream browser redistribution of the exact upstream checkpoint still require verified terms. |
| ResNet50, both experiments | Keras Applications ResNet50 with ImageNet pretraining, followed by PlantVillage training | Same rights blocker. A 94 MB download per model also imposes a material cost on mobile visitors. |

The Keras repository grants rights in its licensed code and points to separately hosted weight files. The ImageNet dataset access terms concern the image database. The reviewed primary sources do not settle downstream permission for the exact weight binaries and resulting transfer checkpoints. Other checkpoints with similar names do not establish this lineage. [MobileNetV2 source](https://github.com/keras-team/keras/blob/v3.13.2/keras/src/applications/mobilenet_v2.py) · [ResNet source](https://github.com/keras-team/keras/blob/v3.13.2/keras/src/applications/resnet.py) · [Keras license](https://github.com/keras-team/keras/blob/v3.13.2/LICENSE) · [ImageNet access terms](https://www.image-net.org/download.php)

Server inference would keep weight downloads away from visitors but would still involve hosting the checkpoints and offering public predictions. The transfer-model online-use rights remain the prerequisite. The original TensorFlow stack exceeds the standard Vercel Python function package limit. If online-use rights become clear, an ONNX-only function is a candidate for a free proof of concept. Measure package size, memory, p95, upload handling and quotas before making an availability claim. [Vercel Function limits](https://vercel.com/docs/functions/limitations) · [Vercel Hobby limits](https://vercel.com/docs/plans/hobby)
