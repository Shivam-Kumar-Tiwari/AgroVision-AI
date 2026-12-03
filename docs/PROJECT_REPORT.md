# Deep Learning Based Plant Disease Detection Using Leaf Images

## Abstract

AgroVision AI is a local plant leaf image classification system and a reproducible benchmark for comparing three neural network architectures. A photograph is mapped to one of the crop and condition pairs represented in the original color PlantVillage collection. The system combines a TensorFlow and Keras training notebook, a Windows CPU inference service built with FastAPI, and a React interface for inspecting predictions and evaluation artifacts. The intended use is academic demonstration and comparison under controlled benchmark conditions.

The data pipeline verifies images, removes exact duplicates by decoded pixel content and groups known views of a physical leaf. FULL preserves the earlier QUICK assignments and reserves additional documented leaf groups. MobileNetV2 and ResNet50 begin with pretrained ImageNet backbones, while the optimized four-block CNN learns from scratch. Model selection uses validation loss within each training stage and validation macro F1 between stages. Held-out performance, paired accuracy differences and matched Windows CPU latency describe different aspects of the system.

{{ABSTRACT_RESULT}}

The experiment addresses the proposal’s goals of classification and computational comparison. Controlled backgrounds, incompletely mapped physical leaves and the closed class set limit external validity. Evaluation on independent field photographs is needed to establish real-world performance.

Keywords include plant disease classification, PlantVillage, transfer learning and CPU inference.

## Introduction and Motivation

Visible changes in leaves often provide clues about plant stress, pest injury and disease. The appearance of these changes varies across species, developmental stages and lighting conditions. Accurate identification can require expertise and evidence from other parts of the plant. A leaf classifier can help students study the image patterns that occur in a benchmark and measurements that matter when moving a model onto a regular laptop.

The project began with a proposal to investigate a convolutional neural network baseline and two families of transfer learning models. The deployment objective translates the comparative experiment into a practical workflow. A student can submit an image, observe the best-scoring crop and condition pair, verify the other leading classes, and inspect which experiment produced the output. The same interface exposes the split, curves and class breakdown behind each imported result.

The prediction target is a categorical class label. PlantVillage includes both healthy crop categories and crop-condition combinations. Some categories describe visible damage, such as spider mite injury. The model learns correlations between the prepared image and these labels. Its output behavior must be evaluated separately from the agricultural significance of any individual image.

The project preserves the proposal’s use of RGB images, 224 by 224 inputs, TensorFlow and Keras, and the intended train, validation and test proportions. Engineering choices add auditable manifests, local upload validation and a portable artifact format.

## Problem Statement and Research Gap

Given one RGB image of a leaf, predict a supported crop-condition label and display the model’s score and leading alternatives. The development problem includes both learning the classifier and delivering its behavior in a repeatable local application. An implementation is useful for the demonstration when its endpoint uses the same class order and deterministic preprocessing as its evaluated checkpoint.

A single accuracy value gives limited insight into unequal class sizes, repeated views, the quality of individual categories, or the cost of running the model. Architectures may also appear to compare favorably when their test sets differ. AgroVision AI uses one experiment identifier and a hash of its partition manifest to tie all model comparisons to the same images.

PlantVillage is an established benchmark with many images taken in preparation conditions that differ from field photographs. The survey of previous work identifies a gap between controlled evaluation and performance under natural backgrounds, occlusions and uneven lighting. This project bounds its held-out evaluation to the provided color dataset and treats generalization as a separate research question.

The application also presents operational gaps explicitly. A missing evaluated model has an unavailable state. A missing benchmark reading has a pending state. A score from a partially completed comparison supports observations about that experiment and model alone.

## Project Objectives and Success Criteria

Develop a reproducible training pipeline that discovers the original color dataset, validates the expected class directories and reports actual counts. Each selected example should be traceable through the manifest using its relative source path, numeric class index derived from the saved class order, decoded-pixel hash and assigned partition. Group overlap and exact duplicate overlap across partitions are verified.

Implement a trainable baseline CNN, a MobileNetV2 transfer learning classifier and a ResNet50 transfer learning classifier. Evaluate each completed classifier on the held-out test partition using the same metrics, and retain the validation curve and best epoch to explain how the checkpoint was selected.

Deliver an accessible web interface and prediction endpoint that work on the available Windows laptop. Image submissions must handle the supported formats, file size and pixel limits. Operators should be able to import an evaluated bundle without changing application source, then replay a held-out example without an internet connection.

| Objective | Verification evidence |
| --- | --- |
| Reproducible partitions | Dataset metadata, relative file manifest and SHA-256 identity |
| Working classification | Real CPU model load and held-out API response |
| Fair comparison | Same manifest, preprocessing and metric definitions |
| Portable demonstration | Local frontend, trusted ZIP import and held-out samples |
| Academic defense | Report, presentation and viva preparation |

## Review of Related Work

Hughes and Salathé [1] introduced a repository of crop leaf images to support plant health research. Mohanty, Hughes and Salathé [2] studied deep classification on the PlantVillage collection across different split sizes and image variants, including a comparison with photographs outside the benchmark. The paper documents the importance of preventing multiple views of the same leaf from spanning evaluation partitions.

AlexNet demonstrated the effectiveness of learned hierarchical image features at ImageNet scale [3]. VGG investigated stacks of small convolutions and deeper networks [4]. These examples motivate a trainable baseline with a receptive field that grows through successive convolution and pooling blocks. The baseline is purpose-built for this experiment and uses a much smaller structure.

He and colleagues [5] introduced deep residual learning, with shortcuts that allow a block to learn a residual function relative to its input. ResNet50 uses those ideas to provide a deep pretrained feature extractor for this project. Sandler and colleagues [6] describe MobileNetV2’s inverted residual blocks and linear bottleneck. Its depthwise and pointwise operations make it a natural candidate to investigate on a standard CPU.

The three models in AgroVision AI share the problem formulation and final metric definitions. The local comparison uses the project’s frozen QUICK and FULL artifacts. Results in the literature provide context for architecture selection and the limitations of controlled datasets.

## Feasibility and Technology

The demonstration system targets a Windows laptop with an Intel Core 5 210H processor, 16 GB of RAM and no discrete NVIDIA GPU. TensorFlow supports CPU inference and the frontend is prebuilt, so the final demonstration uses a single local server. A development setup requires Python, Node.js with npm and disk space for packages and model archives. Initial data preparation requires additional storage for the download, extracted color images and split exports.

The default training target is a free Google Colab GPU runtime. Its availability and session duration vary, which motivates immediate exports and an optional Drive mount. Kaggle notebooks are another compatible GPU venue when the dataset is attached and internet access is available for the pretrained weights. A MobileNetV2-only Windows CPU entry point runs the Quick experiment when a GPU is unavailable.

Python is used for path validation, image handling, training, evaluation and serving. TensorFlow and Keras define the networks and serialize portable models. Pillow decodes uploads, NumPy represents image arrays and scikit-learn calculates metrics. React and TypeScript render typed workflow states. Vite builds the application and the frontend bundles its assets locally.

The operational budget excludes paid APIs, hosted databases and external inference servers. Internet access is required during initial dependency and weight acquisition. After installation and bundle import, uploading a held-out file or personal photo is a local operation.

## Dataset Provenance and Class Structure

The original PlantVillage study describes 54,306 images and 38 crop-condition classes across 14 crops [2]. The project’s Kaggle archive has 54,305 original color files, 54,305 grayscale files and 54,306 segmented files [9]. Removing the Kaggle UUIDs and mask suffixes identifies one segmented grape Esca source stem, fam_b.msls 4430, without a corresponding original color entry in this release. The RGB corpus therefore starts at the observed count.

Examples include healthy tomato, potato early blight, orange citrus greening, and distinct maize leaf conditions. Even though some diseases recur across crops, the target combines crop and condition, so tomato early blight and potato early blight remain separate classes. Sorting raw source identifiers gives a stable label order retained in each artifact.

Label frequencies are uneven. QUICK selects up to 300 usable images per class. FULL keeps every eligible original RGB image after validation. Exact deduplication removes 21 RGB duplicates, leaving 54,284 unique images across the three partitions. There are zero unreadable or cross-label conflicting images in this source audit.

| Item | Source or definition |
| --- | --- |
| Primary source | Kaggle PlantVillage dataset by abdallahalidev |
| Alternate sources | User-supplied original color ZIP and authors’ repository |
| Benchmark | 54,306 images, 14 crops, 38 classes |
| Observed source archive | 54,305 candidate color files |
| Label representation | Sorted source crop and condition identifiers |

{{FIG:distribution}}

## Validation and Duplicate Removal

The notebook first checks that exactly one eligible color image root contains the expected number of class directories and that those names cover 14 crops. It enumerates JPG, JPEG and PNG source files. Each candidate is verified, reopened and converted after applying its EXIF orientation. Decode errors count as invalid images and are excluded from later stages.

The SHA-256 of decoded RGB content and image dimensions detects exact duplicates even when file names differ. Images connected by an identical pixel hash enter the same group before a representative is selected. If a connected group includes conflicting class identifiers, the entire group is excluded and the exclusion count is recorded. Resized or moderately recompressed views may evade exact pixel matching.

The authors’ leaf map associates original file stems with specific physical leaves. The input filenames may include a randomized UUID prefix. Stripping that prefix permits matching the original stem. A returned mapping is accepted when its class identifier agrees with the source folder. Shared leaf identifiers and pixel duplicates define connected components. Unmapped images are grouped by exact pixel identity only.

The grouping and duplicate checks precede sampling and split assignment. This order prevents the same known group being counted once in each evaluation partition. The reproducible manifest makes the operation inspectable when comparing runs.

## Partitioning and Training Pipeline

The FULL allocator fixes all 11,227 QUICK assignments first, then assigns the remaining connected leaf groups. It reserves novel documented groups for the test set and allocates remaining groups toward class-stratified 70/15/15 targets using seed 42. The common test subset retains the original 1,686 QUICK test rows with matching labels and RGB hashes.

Because whole groups and integer image counts must be preserved, the split proportions are approximate. For reproducibility, the final rows are sorted by partition and relative path before being serialized. The manifest and experiment settings are hashed. Resume operations compare the payload before reusing an immutable file. All architectures in the notebook consume that same manifest.

The tf.data stream loads and resizes one batch at a time. Parallel decoding and prefetching overlap input preparation and fitting. FULL uses horizontal flipping, modest rotation and zoom, small translations and conservative brightness and contrast variation during training. Validation and testing use deterministic decoding and resizing.

{{FIG:training}}

## Development Phases and Frozen Splits

{{SPLITS}}

Phase 1 produced the initial MobileNetV2 deployment from a CPU QUICK fallback. Phase 2 added the original Custom CNN and ResNet50 on the same QUICK partitions. Phase 3 compared the extended and four-block CNN candidates on validation and deployed the four-block winner. Phase 4 extended the corpus, optimized the training schedules on Colab and retained the working QUICK models for paired evaluation.

The independent FULL test subset holds 1,743 images from 355 documented leaf groups absent from every QUICK partition. It covers 25 classes with available documented groups. The independent subset and shared subset are both part of the 8,497-image FULL test partition.

## Custom Convolutional Baseline

The baseline learns the full representation from the selected training data. Input RGB intensities are rescaled to the zero-to-one range. A sequence of convolution blocks uses 32, 64 and 128 filters. Each block applies a convolution, batch normalization, a rectified linear activation and max pooling. The first convolution also lowers spatial resolution to reduce the computational cost of subsequent layers.

Convolutions learn local feature responses using a shared set of weights across image positions. Pooling summarizes nearby activations and reduces spatial dimensions. Successive layers can integrate early patterns such as edges with larger patterns such as spots, textures or discoloration. Global average pooling summarizes the final feature maps in a fixed-length vector and avoids a large fully connected layer after flattening.

A dropout layer regularizes the feature vector during fitting. A dense softmax layer has one unit per class. The optimized CNN adds a 256-filter block, uses two convolutions per block and places a 128-unit dense layer between global average pooling and dropout. Both CNNs learn their weights from scratch.

| Stage | Design |
| --- | --- |
| Input | RGB leaf image resized to 224 by 224 |
| Feature blocks | 32, 64 and 128 filters with normalization, activation and pooling |
| Aggregation | Global average pooling and dropout |
| Classifier | One softmax unit per PlantVillage class |

## MobileNetV2 Transfer Learning

MobileNetV2 is the first training stage because its architecture provides an efficient candidate for the CPU demonstration. It combines depthwise separable convolutions with inverted residuals and linear bottlenecks [6]. A depthwise operation applies spatial filtering to each channel, followed by a pointwise operation that combines channels. The network uses intermediate expansion so spatial filtering can operate on a richer representation while keeping the bottleneck compact.

The ImageNet model is initialized without its original classifier. The new head uses global average pooling, dropout and a 38-class softmax. FULL first fits this head with the backbone frozen, then unfreezes upper layers from block 13 at a lower learning rate. Batch normalization remains in inference mode to preserve its running statistics [10].

The Keras graph embeds MobileNetV2’s required conversion of RGB values from zero to 255 into the minus-one to one range. The external image processor only decodes, corrects orientation and resizes. The exported model is rebuilt in float32 and populated with the selected checkpoint’s learned weights, then the deployable model is evaluated and saved.

Although architecture efficiency motivates its priority, the experiment must measure the actual file size, held-out metrics and latency. Deployment suitability depends on the target machine and on the relative cost of mistakes for the intended application.

## ResNet50 Transfer Learning

ResNet50 represents the deeper transfer learning alternative. Residual blocks combine a computed transformation with a shortcut connection. The shortcut provides a path for the input signal and gradients through the stack. Spatial or channel dimension changes can use a projection to make the two paths compatible, as described in the residual learning paper [5].

The experiment initializes the network with ImageNet weights and discards its original classifier. The frozen feature extractor runs in inference mode and feeds the same type of pooled, dropout-regularized classification head used for MobileNetV2. The model uses a dedicated input transform. It changes RGB order to BGR and subtracts the corresponding ImageNet channel means.

For portability, the transform is implemented as a fixed one-by-one convolution with a channel-permutation kernel and bias. Built-in layers allow standard Keras safe-mode loading in the application. The inference service sends the same input range and image shape to each model without needing to identify or duplicate that transform.

ResNet50 was selected in place of a larger ResNet variant to make the intended comparison practical in a free GPU session. A deeper model can require more compute and storage. Whether those costs purchase better held-out performance in this experiment depends on results from the common split.

## Model Fitting and Checkpoint Recovery

FULL uses Adam, sparse categorical cross-entropy and integer labels. The initial learning rate is 0.0005 for scratch and frozen-head training. Fine-tuning starts at 0.00002 for MobileNetV2 and 0.00001 for ResNet50, which unfreezes its final residual stage while keeping batch normalization frozen. Batch size starts at 32, with recovery to 16 or 8 after a memory failure.

Early stopping and learning-rate reduction monitor validation loss. Epoch commits save the Keras model, optimizer and callback state before updating the Drive journal. The minimum validation loss identifies the checkpoint within each stage. The converted float32 candidates are ranked by validation macro F1 across stages, with validation loss breaking ties. The winning checkpoint is locked before any held-out evaluation.

The runtime checks GPU availability and chooses float16 mixed precision only on compatible GPU hardware. The probability output is float32. After training, the notebook builds an equivalent float32 deployment graph and transfers the weights. A held-out evaluation of that graph measures the model that will actually be imported.

The comparison excludes configuration changes after seeing test scores. If learning rates, augmentation or head structures need revision, decisions should use the training and validation partitions, followed by a new controlled evaluation with clearly recorded configurations.

## System Architecture

The system has an offline-capable application and a separate notebook-driven research workflow. Training outputs a trusted ZIP with model weights, metadata, class mappings and evaluation files. The local importer verifies the archive and stages it into a versioned snapshot. The production server serves the compiled frontend and API on the same loopback address.

The React frontend sends a multipart request containing the selected image, experiment and model identifier. FastAPI resolves the selected snapshot, validates the image and calls its Keras model on the CPU. The resulting scores are mapped to class identifiers in the order saved by the notebook. The local disease catalogue supplies readable names, symptoms and general precautions.

Model registry entries are created lazily. The runtime retains at most two loaded models in a least-recently-used cache. Dataset and metrics routes read artifacts without loading models. The QUICK/FULL selector leaves the other snapshot available. The default is stored separately, and QUICK can be selected as a rollback.

{{FIG:architecture}}

## Artifact Contract and Data Flow

The ZIP root contains a manifest whose schema version and experiment identity define the package. Its file table records a SHA-256 checksum for each included member. Model folders contain a Keras model, class names, metadata, metrics, a training history, a confusion matrix and a classification report. Dataset files contain the split manifest and distribution tables, experiment configuration and held-out examples.

The importer only permits expected file paths and checks that the manifest agrees with the files in the archive. It verifies checksums, experiment and split consistency, class mapping shape and the preprocessing declaration. Each included model performs a real CPU prediction on a recorded held-out example before the active pointer changes. Versions are stored separately so an interrupted staging operation leaves the previously active artifact available.

This architecture makes experiment provenance available without including the full raw dataset inside the deployment bundle. The shipped held-out samples demonstrate the application and can be traced to relative source paths. The canonical split hash enables browser views and the report generator to associate results with the appropriate experiment.

{{FIG:dataflow}}

## Inference Pipeline and API

The prediction endpoint accepts a multipart JPG, JPEG or PNG upload and a model identifier. It limits the compressed payload to 10 MB and checks decoded dimensions against a 20-megapixel cap. Pillow checks the image signature and integrity and reports a validation error when the file cannot be decoded. The server keeps the submitted bytes in memory for processing and stores no upload images.

After orientation correction, RGB conversion and bilinear resize, the service produces a float32 array containing values in the range zero to 255. The selected model performs its embedded transformation before feature extraction. The service checks that the output contains finite probabilities whose sum is close to one. The top three labels are ordered by score consistently and the response includes the selected model and measured forward-pass time.

{{FIG:inference}}

| Route | Purpose |
| --- | --- |
| GET /api/health and /api/models | Runtime and model availability |
| POST /api/predict | Validated image classification |
| GET /api/dataset and /api/samples/{filename} | Provenance and held-out examples |
| GET /api/metrics and /api/metrics/{model_id} | Experiment evaluation |
| GET /api/diseases and /api/diseases/{class_id} | Local crop-condition references |

## Frontend and User Workflow

The overview shows benchmark counts, selected experiment counts and local model availability. Benchmark totals are identified as collection statistics. The detection view allows a file picker, drag and drop, replacement and removal. An uploaded image is previewed before analysis. A held-out sample can be selected from the active dataset for a repeatable demonstration.

The result presents crop, condition, health status, probability, runtime and the next two classes. A low-confidence warning appears below the chosen threshold of 0.65. This threshold is a user-interface cue. It has not been calibrated against an external field dataset. The result page links to general disease information and symptoms when the local reference library contains the predicted class.

The model comparison page displays evaluation measurements, while the analytics page shows curves, per-class scores and a scrollable confusion matrix. The disease library is searchable by name, crop and health state. Links to published sources are optional during the offline demonstration. The About page displays the student’s academic details and the model import procedure.

{{FIG:dashboard}}

## Evaluation Protocol

The training partition fits model parameters, the validation partition selects the checkpoint, and the test partition is reserved for the final held-out result. The exact experiment and split identifiers must agree before metrics are compared. The analysis retains the count of test observations for every category and the complete confusion matrix so overall figures can be checked against their denominators.

Accuracy is the number of diagonal entries divided by total observations. Precision among predictions of one class is the fraction that were correct. Recall among actual examples of the class is the fraction retrieved. F1 is the harmonic mean of a class’s precision and recall. Macro scoring averages across classes with equal weight, whereas weighted F1 uses class support. The difference can reveal sensitivity to imbalanced support.

The repeat benchmark records file size, parameter count, and 30 timed batch-one inferences after five warm-ups. All six models use the same three shared held-out JPEG files, four TensorFlow intra-operation threads and two inter-operation threads. Timings cover in-memory image decoding, orientation correction, resizing and synchronized inference. The interface’s per-image timer measures the forward pass.

{{FIG:comparison}}

## Experimental Results

{{RESULTS}}

These two tables report each experiment’s complete held-out partition. The paired comparison uses a common denominator and the same individual photos.

## Paired Evaluation and Independent Leaf Groups

{{PAIRED}}

The intervals resample leaf groups 2,000 times. Shared QUICK scores were inspected during earlier development, so the paired comparison is exploratory. Both dataset size and training strategy changed. The design cannot isolate their individual effects. The independent test subset evaluates 25 classes within PlantVillage, and its macro average covers those classes.

## CPU Benchmark and Deployment Choice

{{CPU}}

## Learning Curves

The curves track fitting and validation over committed epochs. The dashed line marks the start of fine-tuning. The held-out test partition is excluded from model selection.

{{FIG:curves}}

{{LEARNING}}

## Confusion Matrices and Difficult Classes

{{FIG:full_confusions}}

{{ERRORS}}

## Custom CNN Optimization Study

{{CNN_STUDY}}

The original model and its Phase 2 benchmark are archived. The optimized QUICK CNN remains selectable alongside the FULL version, so the earlier architecture study and later corpus expansion can be inspected separately.

{{FIG:cnn_confusion}}

## Software Testing and Demonstration

Backend tests exercise health, model discovery, missing models and metrics, image corruption, unsupported formats, oversize uploads and preprocessing. Import tests verify that paths outside the declared package are rejected and an invalid import leaves the active pointer intact. The notebook is schema-validated and every Python cell is compiled.

With an active evaluated model, the prediction smoke test uploads actual held-out files. It checks that class IDs are valid, scores are in descending order, latency is measured and the test-set count matches the confusion matrix. This confirms integration behavior. The held-out evaluation measures classification quality independently.

Frontend checks include TypeScript, lint and a production Vite build. Browser verification covers navigation, desktop and narrow layouts, sample selection, model availability, analysis and result rendering. The demonstration selects one labeled held-out image and records the model’s prediction as returned by the API.

{{VERIFICATION}}

{{FIG:detection}}

## Comparison and Analytics Views

{{FIG:comparison_ui}}

{{FIG:analytics_ui}}

## Limitations and Future Work

The largest validity constraint is the match between the benchmark and target conditions. PlantVillage images often show isolated leaves or controlled backgrounds. In a natural scene, uneven illumination, camera processing, multiple objects, unfamiliar cultivars and multiple disorders can change the feature distribution. A high confidence score can still accompany a wrong label when the classifier is forced to choose from the closed set.

The dataset also has rare categories and incomplete source leaf identifiers. Exact pixel checks cannot reliably detect near-duplicates, and missing source grouping allows residual relatedness between partitions. A stronger field study would collect independent examples across locations, seasons and devices with a clear annotation process.

The model classifies a crop-condition label. It does not measure disease severity or determine a treatment. Calibration should be evaluated before thresholds are interpreted as probabilities of correctness. A possible later deployment study would compare calibrated confidence, abstention rules and test-time field robustness using independently collected samples.

Replication across more group-stratified seeds and a controlled comparison using the same training schedules would help separate data scale from optimization. An independently collected, expert-annotated field set is necessary to quantify generalization and calibrate confidence.

## Conclusion

AgroVision AI links the academic comparison of leaf classification models to an operational local application. The workflow connects original color images to an auditable, grouped test partition and retains the exact class order used by the deployed model. By storing both held-out metrics and runtime measurements alongside the classifier, the application makes classification behavior and deployment trade-offs inspectable.

{{CONCLUSION_RESULT}}

The system can be demonstrated offline with imported examples. Its scope remains recognition of the labels and conditions covered by the benchmark. Independent field data and further controlled comparisons are required for broader deployment conclusions.

## References

1. Hughes, D. P., and Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060. https://arxiv.org/abs/1511.08060

2. Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419

3. Krizhevsky, A., Sutskever, I., and Hinton, G. E. (2012). ImageNet Classification with Deep Convolutional Neural Networks. Advances in Neural Information Processing Systems, 25. https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks

4. Simonyan, K., and Zisserman, A. (2014). Very Deep Convolutional Networks for Large-Scale Image Recognition. arXiv:1409.1556. https://arxiv.org/abs/1409.1556

5. He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR, 770–778. https://doi.org/10.1109/CVPR.2016.90

6. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 4510–4520. https://doi.org/10.1109/CVPR.2018.00474

7. Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning. MIT Press. https://www.deeplearningbook.org/

8. PlantVillage Dataset and source leaf grouping data. https://github.com/spMohanty/PlantVillage-Dataset

9. Kaggle copy of the PlantVillage dataset. https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset

10. Keras. Transfer learning and fine-tuning guide. https://keras.io/guides/transfer_learning/
