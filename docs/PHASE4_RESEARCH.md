# AgroVision AI Phase 4 research protocol

## Verified QUICK baseline

| Model | QUICK test accuracy | Macro F1 | Local CPU median |
| --- | ---: | ---: | ---: |
| Original Custom CNN, archived | 38.91% | 38.74% | 16.83 ms |
| Optimized four-block Custom CNN | 93.36% | 93.48% | 26.16 ms |
| MobileNetV2 | 92.65% | 92.66% | 93.49 ms |
| ResNet50 | 94.07% | 94.05% | 168.06 ms |

The optimized CNN reached 94.72% validation accuracy at its selected epoch. QUICK `quick-57dd22e00b33561e` uses 7,855 training, 1,686 validation and 1,686 test images. MobileNetV2 and ResNet50 used six-epoch head-only schedules. The original CNN's much lower scores warranted a separate scratch-trained four-block experiment. The limited per-class QUICK sample, different train schedules and prior inspection of the test results limit the conclusions that can be drawn from model rankings. Training times across different hardware are descriptive. The paired comparison uses the three active QUICK models, including the optimized CNN. The original CNN stays in the research backup.

The three optimized QUICK timings use the same Windows release benchmark protocol as FULL. The archived baseline’s 16.83 ms comes from its historical benchmark and is descriptive. The private research workstation retains checksum-verified QUICK snapshots and the original CNN archive.

## Dataset audit and frozen partitions

| Measure | Count |
| --- | ---: |
| Published benchmark | 54,306 |
| Downloaded original color files | 54,305 |
| Readable color files | 54,305 |
| Exact decoded RGB duplicates removed | 21 |
| Unreadable files or cross-label hash conflicts | 0 |
| Unique eligible images | 54,284 |
| Training | 37,352 |
| Validation | 8,435 |
| Test | 8,497 |
| Exact QUICK shared test subset | 1,686 |
| Independent documented-group subset of FULL test | 1,743 |

The audited Kaggle ZIP contains 54,305 original color files, 54,305 grayscale files and 54,306 segmented files. After the Kaggle UUID and segmented-mask suffix are removed, the one extra segmented source stem is `Grape___Esca_(Black_Measles)/fam_b.msls 4430`. The color tree has no matching original RGB entry. Both grayscale and segmented trees were excluded. The audited archive SHA-256 is `08bf3315bacb7d36f4e37ae47bdad7562761c261fa2cb0b4ba76cc606c3b912f`. [Kaggle dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) · [Published benchmark](https://doi.org/10.3389/fpls.2016.01419)

FULL `full-63a0a0dd0ce760a2` retains the same 38-class index and 14 species. Its split SHA-256 is `63a0a0dd0ce760a2a4ea12253d41a8fc35d47464b4d18d061d53552434956f81`. The manifest records image paths, class IDs, decoded RGB hashes, source-leaf groups and partition assignments. The allocator groups exact duplicates and documented physical leaves before applying seed-42 class stratification. All 11,227 QUICK paths, RGB hashes and assignments are preserved. Group boundaries and QUICK assignments account for departures from exactly 70/15/15.

Official grouping identified leaf IDs for 40,483 retained images, including IDs inherited through verified equivalent images. The independent subset covers 355 documented leaf groups and 25 classes with eligible groups absent from every QUICK split. Images with unknown leaf IDs can only be linked by exact decoded RGB hashes. Unrecognized photographs of the same leaf may still span splits. [Official PlantVillage grouping metadata](https://github.com/spMohanty/PlantVillage-Dataset/tree/master/leaf_grouping)

Training counts range from 104 healthy potato leaves to 3,853 orange citrus greening images. The initial schedule uses ordinary shuffled batches. The optional `CLASS_BALANCE="sqrt"` applies normalized inverse-square-root class weights. Compare a weighting change on validation only before locking any held-out evaluation. Macro and per-class F1 expose errors on small classes.

## Colab execution

1. Upload `agrovision_phase4_full_colab.ipynb` to Colab. The exact FULL reproduction also needs the matching privately retained companion archive, `AgroVision_AI_Phase4_Full_Colab.zip`, with its frozen QUICK reference. If available to you, put it in `MyDrive/AgroVision`. Files uploaded to the Colab Files root or `/content` are also detected. Set `KIT_PATH` in section 1 for a different path.
2. Choose **Runtime → Change runtime type → T4 GPU**. Run sections **1–7** in order. Leave CPU opt-in off. If section 1 requests Keras 3.13.2, install the displayed version, restart the Colab session and rerun sections 1–7. Allow about 8 GiB free on the Colab VM and leave several GiB available on Drive for checkpoints and exports.
3. Section 3 uses KaggleHub by default. If Kaggle requests authentication, add `KAGGLE_API_TOKEN` in Colab Secrets and allow notebook access. For a local Kaggle archive saved on Drive, set `DATASET_ZIP` to its full Colab path and rerun sections 1–7. Section 3 extracts only the original color tree to VM disk. Check section 5 for the split fingerprint above. A different source image set produces a different FULL experiment.
4. Train and immediately evaluate one model per session when using free Colab. Use `TRAIN_CNN=True` and sections **8–9** for the CNN. For MobileNetV2 or ResNet50, enable the corresponding switch in section 1, rerun **1–7** and run **10–11** or **12–13**. The controls permit all three in one session if resources allow.
5. Once all three exports are ready, run **14–17**. Download the cumulative ZIP from `MyDrive/AgroVision/Phase4-FULL/full-63a0a0dd0ce760a2/exports`. Individual model ZIPs appear there after sections 9, 11 and 13. Section 16 saves the figures on Drive.

The defaults are batch 32, up to 50 scratch epochs and up to 15 epochs each for the transfer head and fine-tuning. The pipeline streams orientation-corrected Pillow bilinear 224 × 224 RGB images from local VM storage and prefetches batches. Horizontal flips, mild rotation, zoom, translation, brightness and contrast apply during fitting. The CNN trains from scratch with the Phase 3 four-block architecture (32/64/128/256 filters, batch normalization, ReLU, pooling and a compact dense head). MobileNetV2 and ResNet50 initialize from ImageNet in the frozen head stage. Fine-tuning enables the upper blocks while keeping batch normalization in inference mode. Adam starts at 0.0005 for scratch/head, 0.00002 for MobileNetV2 fine-tuning and 0.00001 for ResNet50 fine-tuning. T4 uses mixed float16 for fitting and the exported models use float32. [Keras transfer learning guide](https://keras.io/guides/transfer_learning/)

Each completed epoch persists its model, optimizer, learning rate, callback state, timing and metrics before the journal updates. On a disconnect, mount the same Drive, keep the same model controls and runtime versions, rerun sections 1–7 and rerun the interrupted pair. One session should own a given model run. A detected GPU memory failure automatically tries batch 16 and then 8. The previous intact epoch can be recovered after an incomplete or damaged latest save. Resume reproduces the split and the epoch shuffle seed. Augmentation random state and GPU arithmetic can vary across runtimes.

## Evaluation and later integration

Early stopping, learning-rate reductions and the within-stage checkpoint use validation loss. Between transfer stages, the exported float32 candidate with the highest validation macro F1 wins, with validation loss breaking ties. The head-only model skips fine-tuning at 0.995 validation macro F1. The checkpoint is locked before opening the test set. The FULL test, shared QUICK test and independent documented-group subset are reported separately. Independent-subset macro averages use classes with test support.

Model exports include per-class results, confusions, train and validation curves, parameter counts, model size, elapsed epoch time and 30 timed batch-one inferences after five warm-ups, including image preprocessing. Group-bootstrap 95% intervals cover accuracy and paired accuracy differences on the exact shared images. QUICK test results were previously examined, so shared comparisons are exploratory. The independent subset covers fewer classes and remains within the curated PlantVillage domain. Neither an accuracy interval nor a softmax confidence score establishes field diagnostic reliability.

## Verified FULL results

| Model | FULL test accuracy | FULL macro F1 | Shared QUICK → FULL accuracy | Shared 95% paired interval | Independent accuracy |
| --- | ---: | ---: | ---: | --- | ---: |
| Optimized Custom CNN | 98.27% | 98.00% | 93.36% → 98.28% | +3.68 to +6.20 pp | 98.91% |
| MobileNetV2 | 97.93% | 97.40% | 92.65% → 97.92% | +4.03 to +6.62 pp | 98.34% |
| ResNet50 | 97.89% | 97.60% | 94.07% → 97.27% | +2.25 to +4.16 pp | 97.76% |

The three submitted archives contain the same dataset files byte-for-byte. The Windows staging verification rehashed all 54,284 source RGB images, checked every QUICK assignment, recomputed accuracy, F1, confusion counts and paired intervals from the stored label predictions, then loaded each float32 model in the pinned Windows runtime. The model and evaluation files retain the cloud checksums in the merged cumulative ZIP.

Separate Colab executions report Tesla T4 and mixed float16 with Python 3.13.16, TensorFlow 2.21.0 and Keras 3.13.2. The CNN selected scratch epoch 23. MobileNetV2 selected cumulative epoch 29 and ResNet50 selected cumulative epoch 17, both during fine-tuning. The exports record epoch journals and runtime details. Account identities are outside the research dataset.

The matched Windows benchmark uses three shared JPEGs, batch size one, four TensorFlow intra-op and two inter-op threads, five warm-up runs and 30 timed runs per model. It records preprocessing and synchronized inference with the same inputs. The FULL CNN measured 26.01 ms median and 27.18 ms p95 with a 4.99 MB model, the most favorable combination of measured test accuracy, latency and size in this deployment.

Both dataset size and training strategy changed in Phase 4. The paired results measure their combined effect within PlantVillage. Inference with the final package is local. The release contains QUICK and FULL switchable snapshots, and Grad-CAM remains outside its scope.
