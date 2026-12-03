# Third-party notices

The repository’s MIT license applies to original AgroVision AI source code. Images, screenshots, academic materials, datasets, trained model artifacts, and third-party components retain their separate terms.

## PlantVillage

Source dataset: [PlantVillage Dataset, Kaggle mirror](https://www.kaggle.com/abdallahalidev/plantvillage-dataset). Kaggle lists this mirror under [Creative Commons Attribution–NonCommercial–ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Dataset reference: David P. Hughes and Marcel Salathé, [An open access repository of images on plant health to enable the development of mobile disease diagnostics](https://arxiv.org/abs/1511.08060), 2015. Benchmark reference: Sharada P. Mohanty, David P. Hughes and Marcel Salathé, [Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419), 2016. The experiment uses [upstream PlantVillage leaf grouping data](https://github.com/spMohanty/PlantVillage-Dataset/tree/master/leaf_grouping).

Obtain the dataset from its source for reproduction. The source publication leaves the PlantVillage photographs and notebook companion archive in the private research workspace.

## Model initialization and libraries

- MobileNetV2 was initialized with the [ImageNet weights referenced by Keras Applications](https://keras.io/api/applications/mobilenet/). Architecture reference: Sandler et al., [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html), 2018.
- ResNet50 was initialized with the [ImageNet weights referenced by Keras Applications](https://keras.io/api/applications/resnet/). Architecture reference: He et al., [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html), 2016.
- The four-block Custom CNN initialization is from scratch. The maintainer keeps all trained weights private while confirming their redistribution terms.
- The Python and frontend dependencies retain their upstream licenses, including [TensorFlow](https://github.com/tensorflow/tensorflow/blob/master/LICENSE), [Keras](https://github.com/keras-team/keras/blob/master/LICENSE), [React](https://github.com/facebook/react/blob/main/LICENSE), [Vite](https://github.com/vitejs/vite/blob/main/LICENSE), [Recharts](https://github.com/recharts/recharts/blob/main/LICENSE), and [Lucide](https://lucide.dev/license). Consult the package license files for the corresponding pinned versions.

## Visual materials

The comparison and analytics images are screenshots of AgroVision AI displaying its evaluation data. The supplied botanical hero art is a separate project visual. The source license does not grant rights in images, screenshots, academic documents, datasets, or model artifacts.
