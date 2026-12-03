# FULL Custom CNN provenance and licensing

The FULL Custom CNN is the scratch-trained model from experiment `full-63a0a0dd0ce760a2`, training run `phase4-8893b900d61e`. It uses a four-block CNN and 38 PlantVillage class scores. The training configuration and checkpoint metadata record scratch training. The Keras archive contains model configuration, metadata and numeric weights. Its checksum identifies the exact evaluated checkpoint.

| Evidence | Value |
| --- | --- |
| Keras export size | 4,989,219 bytes |
| Keras export SHA-256 | `605c1a0041570418aa047e07e4c939ca53801972fb8954fd1b2e92023805c7c3` |
| Approved ONNX conversion size | 4,846,977 bytes |
| Approved ONNX conversion SHA-256 | `bd04b48846885cb64e8ee7a329192438042769a3546ee2795d8d96e160bcb8ad` |
| Frozen FULL split SHA-256 | `63a0a0dd0ce760a2a4ea12253d41a8fc35d47464b4d18d061d53552434956f81` |
| Audited Kaggle RGB archive SHA-256 | `08bf3315bacb7d36f4e37ae47bdad7562761c261fa2cb0b4ba76cc606c3b912f` |
| Maintainer repository commit | `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` |

## Original image identity

The project's Kaggle archive supplied 54,305 original color images. Exact decoded RGB deduplication left 54,284 frozen entries. A blobless checkout of the maintainer repository at the pinned commit yielded 54,305 files in `raw/color`. For every FULL manifest entry, the audit read the original file bytes from the audited archive and computed Git's object ID as SHA-1 of `blob <byte count>\0` followed by the file contents. It then looked for that blob ID in the same class directory in the pinned Git tree. This checks byte identity even when the mirror assigns different filenames. The check used the original file bytes without re-encoding and fetched tree metadata without downloading images.

| Partition | Frozen images | Same-class original Git blob matches |
| --- | ---: | ---: |
| Training | 37,352 | 37,352 |
| Validation | 8,435 | 8,435 |
| Test | 8,497 | 8,497 |
| Total | 54,284 | 54,284 |

The matches cover all 38 classes. The byte audit ties the frozen experiment to the original color image content that the authors distributed. [PlantVillage original RGB tree at the pinned commit](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color)

## Applicable source notices

The original dataset release paper by David P. Hughes and Marcel Salathé says the images were released under Creative Commons Attribution-ShareAlike 3.0 Unported and states that algorithms trained on the data fall under the same license. The author's current Hugging Face dataset carries the same license designation and the maintainer's GitHub README points to that distribution. These are firsthand notices for the original material and trained algorithms. [Original release paper, page 7](https://arxiv.org/pdf/1511.08060#page=7) · [Author's dataset card](https://huggingface.co/datasets/mohanty/PlantVillage) · [CC BY-SA 3.0 legal code](https://creativecommons.org/licenses/by-sa/3.0/legalcode)

The Kaggle mirror actually used for training displays CC BY-NC-SA 4.0. The byte match gives a basis to rely on the authors' independent licensing grant for the underlying images. Rights in any added mirror content, its arrangement where protected, and any separate agreement accepted when obtaining access still need their own analysis. The stored training lineage identifies the public Kaggle dataset and contains no record of any separate agreement. [Kaggle dataset listing](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) · [Kaggle Terms of Use](https://www.kaggle.com/terms) · [CC BY-NC-SA 4.0 legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)

Creative Commons explains that whether a trained model is an adaptation depends on which uses require copyright permission in the applicable jurisdiction. Its conservative guidance recommends honoring ShareAlike when publicly releasing a model based on ShareAlike training material. Where a NonCommercial condition applies, a free download alone does not determine whether that use is noncommercial. A portfolio aimed at internships or customers can create ambiguity under that condition. The authors' explicit BY-SA statement offers a stronger basis for this model than a general assumption about copyright in numerical weights. [Creative Commons AI training guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/) · [Creative Commons FAQ](https://creativecommons.org/faq/)

## Approved model-only release

Shivam Kumar approved public distribution of the browser ONNX conversion of this exact scratch checkpoint under **CC BY-SA 3.0 Unported**. The model-specific notice identifies the converted artifact and its private Keras reference by SHA-256. The original Keras export, other checkpoints, raw and sample images, private academic materials and all-model bundles are outside the approval. The MIT license covers the project's original application code. [Model license notice](FULL-CUSTOM-CNN-MODEL-LICENSE.md) · [Model card and conversion verification](FULL-CUSTOM-CNN-MODEL-CARD.md)

Attribute the AgroVision AI FULL Custom CNN to Shivam Kumar and the PlantVillage original color dataset to David P. Hughes and Marcel Salathé. Source images were obtained through the Kaggle mirror, deduplicated by decoded RGB pixels, grouped where leaf identity was known, then split into frozen partitions. Cite both the [original dataset release](https://arxiv.org/abs/1511.08060) and [benchmark paper](https://doi.org/10.3389/fpls.2016.01419). Include the [model license text link](https://creativecommons.org/licenses/by-sa/3.0/legalcode) with the approved conversion.
