# Viva preparation

1. **What is AgroVision AI?** A local application and reproducible experiment that assign a crop-condition label to a leaf image and show the underlying evaluation.
2. **Why use leaf images?** Many plant conditions leave visible patterns such as spots, discoloration and texture changes on leaves.
3. **What is the prediction target?** One crop-condition pair from 38 PlantVillage labels. Each healthy crop label is a distinct class.
4. **What is a convolution?** A shared learned filter slides across an image or feature map and measures local responses.
5. **What is a convolutional network?** A neural network that builds increasingly complex spatial features through learned filtering and nonlinear layers.
6. **What does filter count mean?** It is the number of output feature maps a convolution produces.
7. **What is a receptive field?** The region of the original image that can influence a unit in a later feature map.
8. **What does max pooling do?** It takes the largest response within each window, lowering spatial resolution.
9. **Why use global average pooling?** It summarizes each final feature map with one value, keeping the classifier head small.
10. **What does ReLU do?** It replaces negative activations with zero and preserves positive values.
11. **What does batch normalization do?** It scales intermediate activations using batch or running statistics depending on training mode.
12. **What is dropout?** It randomly zeros activations during training and is disabled during inference.
13. **What is softmax?** It converts a vector of scores into nonnegative values that sum to one.
14. **Is a softmax score an independently verified diagnosis?** It is a score over the model’s supported classes. Reliable diagnosis requires additional evidence.
15. **What is transfer learning?** Reusing a model trained on a source dataset and adapting it to a new task.
16. **What is ImageNet used for here?** It provides pretrained feature extractors for MobileNetV2 and ResNet50.
17. **Why freeze the backbone?** It reduces trainable parameters and preserves pretrained representations while fitting the new classifier.
18. **Why run the frozen backbone with training disabled?** It keeps batch normalization on stored statistics during head fitting.
19. **What is depthwise separable convolution?** A depthwise spatial filter per channel followed by a pointwise convolution that combines channels.
20. **What is the MobileNetV2 inverted residual?** A compact input expands internally, applies depthwise filtering, then is projected into a narrow output.
21. **Why a linear bottleneck?** A linear projection preserves signals that a nonlinear activation could suppress in a narrow representation.
22. **What is a residual connection?** A block adds its learned transformation to a shortcut signal.
23. **Why choose ResNet50?** It provides a deeper residual alternative while keeping training and deployment costs more practical than larger variants.
24. **What is the baseline?** A small CNN with 32, 64 and 128 filters in its feature blocks, trained from scratch.
25. **What does data augmentation do?** It exposes the classifier to modest variations of the training images to improve robustness.
26. **Which augmentations are used?** FULL uses horizontal flipping, small rotations, zoom, translation and conservative brightness and contrast changes during training.
27. **Why resize to 224 by 224?** Fixed dimensions make batching predictable and suit both pretrained backbones.
28. **Why use only color images?** Color carries symptom information. A grayscale or segmented copy of the same image can otherwise leak across partitions.
29. **How are duplicates detected?** The project hashes dimensions and orientation-corrected decoded RGB pixels.
30. **How do repeated leaf views stay together?** Original file stems are mapped to physical leaf groups where the authors provide that linkage.
31. **What is stratification?** Preserving class representation while distributing examples between partitions.
32. **Why does the split vary slightly from 70/15/15?** Related views are assigned as whole groups and image counts are integers.
33. **What are the roles of the three partitions?** Training fits weights, validation selects checkpoints, and the held-out test subset estimates benchmark performance.
34. **What is data leakage?** Information tied to evaluation samples enters training or model selection and biases reported performance.
35. **What is overfitting?** The model learns patterns specific to training examples and performs worse on independent data.
36. **What does sparse categorical cross-entropy measure?** The negative log score assigned to the correct integer-coded class.
37. **What is Adam?** An optimizer that uses estimates of gradient moments to adapt update sizes.
38. **How does early stopping work?** Validation loss is monitored and fitting stops after consecutive epochs without improvement.
39. **What is the role of the checkpoint?** It preserves recoverable model and optimizer state. For FULL, validation loss chooses within each training stage and validation macro F1 chooses between stage candidates.
40. **How is accuracy defined?** The fraction of held-out images classified correctly.
41. **What is precision?** Correct predictions of a class divided by all predictions of that class.
42. **What is recall?** Correct predictions of a class divided by all actual examples of that class.
43. **What is F1?** The harmonic mean of precision and recall.
44. **What is macro F1?** The unweighted mean of the per-class F1 scores, so each class contributes equally.
45. **What is weighted F1?** The average per-class F1 weighted by the number of test examples in each class.
46. **How do you read the confusion matrix?** A row is an actual class, a column is a predicted class, and the diagonal records correct predictions.
47. **Why are training and latency measured independently?** Training includes repeated passes and gradient updates. Deployment latency concerns an inference request under specified hardware conditions.
48. **Why can Colab GPU time differ from local CPU time?** The devices have different execution resources and runtime configurations. The benchmark records the hardware and timing procedure.
49. **What is FastAPI’s responsibility?** It validates uploads, loads an evaluated model on CPU, maps its output and exposes experiment data.
50. **What is React’s responsibility?** It manages upload, preview, request state, result presentation and navigation.
51. **Where is model preprocessing applied?** Orientation and resizing are external. Model-specific normalization is inside each Keras graph.
52. **How are trained models installed?** The importer verifies manifest checksums and class mappings, runs real CPU inference and activates the validated snapshot.
53. **Why are there unavailable models in the interface?** Their evaluated artifacts have not been imported or could not be verified.
54. **What affects generalization to field photos?** Background, lighting, cultivation conditions, unidentified crops and labels outside the benchmark.
55. **What would you improve next?** Collect an independent field dataset to study generalization and calibration. Repeat training across several seeds under harmonized hardware and precision.
56. **Which model led the QUICK held-out comparison?** ResNet50 achieved 94.07% accuracy and 94.05% macro F1. Optimized Custom CNN achieved 93.36% and 93.48%. MobileNetV2 achieved 92.65% and 92.66%. The archived CNN achieved 38.91% and 38.74%.
57. **How were the original test images preserved?** Phase 2 reused the frozen split manifest and class order and verified the RGB hashes for all selected images.
58. **Why report the training hardware?** MobileNetV2 trained on Windows CPU. Custom CNN and ResNet50 trained on a Tesla T4 with mixed precision. The same test set supports score comparisons while training conditions still differ.
59. **How were deployment costs measured in the final release?** Six models used the same CPU, three shared JPEGs, batch size one, five warm-ups and 30 timed calls including image preprocessing. TensorFlow used four intra-op and two inter-op threads.
60. **Why did the original CNN score lower?** It stopped after five epochs and strongly overpredicted healthy tomato. Both short training and limited feature capacity are plausible contributors. Phase 3 changed the training schedule and the architecture, so the experiment cannot isolate either effect.
61. **Which model would you demo on this laptop?** The optimized FULL CNN achieved 98.27% accuracy and 98.00% macro F1, with 26.01 ms median local CPU latency and a 4.99 MB model.
62. **Did training the original architecture longer help?** The extended three-block run reached 82.33% validation accuracy. The four-block run reached 94.72% validation accuracy and won by validation macro F1.
63. **Did you test both Phase 3 candidates on the test set?** Only the locked validation winner was evaluated on test. The extended candidate’s 82.33% is a validation result.
64. **Why is the original CNN absent from the detection dropdown?** It is preserved as a research baseline with its own curves, confusion matrix, and benchmark. Detection serves the three active models.
65. **How many original RGB images were eligible for FULL?** There were 54,305 original color files. Removing 21 exact duplicates left 54,284 unique images.
66. **Why is the starting count one below the published benchmark?** The audited archive contains one segmented grape Esca entry without a matching color original. Only original color files were eligible.
67. **How many files were actually used for fitting?** FULL used 37,352 training examples. Another 8,435 were used for validation, and 8,497 were held out for testing.
68. **What is the shared test set?** The original 1,686 QUICK test images in the FULL manifest. Both model versions predict the exact same images for the paired comparison.
69. **What is the independent documented-leaf subset?** It contains 1,743 FULL test images from 355 known leaf groups absent from QUICK, spanning 25 supported classes.
70. **What were the FULL transfer-model results?** MobileNetV2 scored 97.93% accuracy and 97.40% macro F1. ResNet50 scored 97.89% and 97.60% on the 8,497-image FULL test.
71. **How much did FULL improve on the paired images?** Accuracy increased by 4.92 percentage points for Custom CNN, 5.28 for MobileNetV2 and 3.20 for ResNet50.
72. **Can the gain be attributed only to more data?** Training schedules also changed, including fine-tuning of the transfer models. The experiment measures the combined effect on the shared images.
73. **Why call the paired comparison exploratory?** Earlier project phases already examined QUICK test scores. The new documented-leaf subset provides a separate check within PlantVillage.
74. **What does a paired confidence interval mean here?** It summarizes how the measured FULL-minus-QUICK accuracy difference varies when documented or inferred image groups are resampled together.
75. **What is the difference between transfer learning and fine-tuning?** Transfer learning starts from a pretrained feature extractor. Fine-tuning updates selected pretrained layers after fitting a new head.
76. **Why reduce the learning rate during fine-tuning?** Smaller steps adapt upper features while reducing large changes to pretrained representations.
77. **Why leave batch normalization frozen in the backbone?** It keeps the running statistics stable while a small group of upper layers is adapted.
78. **How were the FULL notebooks recovered after a GPU disconnect?** The Drive journal points to complete checksummed epoch saves. The notebook reloads the last intact checkpoint with optimizer and callback state.
79. **Why use mixed precision in training?** A compatible GPU can use less memory and accelerate matrix operations. The inference exports use float32 probabilities.
80. **What is P95 latency?** The 95th percentile of timed calls. Only about five percent of the measured calls took longer.
81. **What steps precede model-specific normalization?** Pillow checks the image, applies EXIF orientation, converts it to RGB and resizes it bilinearly to 224 × 224.
82. **What differs between the three preprocessing layers?** The CNN scales to zero through one. MobileNetV2 scales to minus one through one. ResNet50 reorders RGB to BGR and subtracts ImageNet channel means.
83. **How does the local app control memory across six models?** It loads an experiment-model pair on demand and keeps the two most recently used models in the cache.
84. **How does the ZIP establish integrity?** A versioned manifest names each file and provides its SHA-256 digest. The importer checks these hashes, the class order and a sample CPU prediction.
85. **What happens if someone uploads a non-leaf image?** An invalid file is rejected. A valid photograph of an unfamiliar object can still receive a crop-condition score, so the result must be interpreted cautiously.
86. **How is overfitting monitored?** Compare train and validation loss, select by validation performance and watch whether validation loss drifts upward after continued optimization.
87. **Why use macro F1 with uneven class sizes?** It gives a rare crop-condition label the same contribution as a common label. Weighted F1 gives common classes more influence.
88. **How can the demo run offline?** After initial dependency installation, the local server serves the frontend, weights, evaluation data, sample images and catalog from disk.
89. **Can the application determine how severe a disease is?** Its target is a crop-condition category. Severity would require separate annotations and validation.
90. **What is the strongest next research step?** Build an expert-labeled field test set across farms, lighting and devices, and compare performance and calibration on those images.
