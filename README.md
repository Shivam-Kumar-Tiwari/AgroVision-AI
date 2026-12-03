# AgroVision AI

**Deep Learning Based Plant Disease Detection Using Leaf Images**

AgroVision AI is a research application for classifying leaf photographs into **38 crop and condition categories** across **14 crop species**. It compares three neural network architectures on frozen PlantVillage splits and makes their predictions, accuracy, and deployment trade-offs inspectable in a React dashboard.

![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11--3.12-3776AB)
![TensorFlow 2.20](https://img.shields.io/badge/TensorFlow-2.20-FF6F00)
![React 19](https://img.shields.io/badge/React-19-087EA4)

[Live demo](https://agrovision-ai-jade.vercel.app/) · [QUICK CNN model release](https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI/releases/tag/v1.1.0) · [FULL CNN model release](https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI/releases/tag/v1.0.0) · [Research results](#research-results) · [Run on Windows](#run-on-windows) · [Deployment](docs/DEPLOYMENT.md)

## Highlights

- **54,284** unique eligible RGB images after a decoded-pixel audit and group-aware split.
- **Six** evaluated model versions across QUICK and FULL, plus an archived original CNN baseline.
- **98.27%** held-out accuracy and **98.00%** macro F1 for the optimized FULL CNN.
- **4.99 MB** Keras export with **26.01 ms** median and **27.18 ms** p95 on the measured Windows CPU.
- Offline Windows inference after setup, with model comparison, training curves, confusion matrices, per-class reports, and a searchable disease library.

## Application preview

![AgroVision AI model comparison, showing shared-test comparisons and local CPU benchmark](docs/screenshots/comparison.png)

![Training and validation accuracy and loss curves with evaluation subset results](docs/screenshots/analytics.png)

The screenshots show the Windows Research Edition. Its Leaf Detection page displays the top three classes and observed inference time for a selected model. See the [third-party notices](THIRD_PARTY_NOTICES.md) for dataset and artwork provenance.

## Dataset and architecture

The project uses original color images from the [PlantVillage mirror on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset). The published benchmark reports **54,306** images. The mirror contained **54,305** original color images. The audit removed **21** exact decoded RGB duplicates to produce **54,284** eligible images. The split keeps documented views of the same leaf together and retains every QUICK assignment in FULL.

| Experiment | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| QUICK | 7,855 | 1,686 | 1,686 | 11,227 |
| FULL | 37,352 | 8,435 | 8,497 | 54,284 |

```mermaid
flowchart LR
    A["PlantVillage color archive"] --> B["Decode, hash and group leaves"]
    B --> C["Freeze QUICK or FULL splits"]
    C --> D["Train CNN, MobileNetV2 and ResNet50"]
    D --> E["Select checkpoint on validation"]
    E --> F["Score held-out images and export metadata"]
```

```mermaid
flowchart LR
    A["Browser and React UI"] --> B["FastAPI on Windows loopback"]
    B --> C["Pillow EXIF correction and 224 × 224 RGB resize"]
    C --> D["Selected Keras model on CPU"]
    D --> E["Top-three classes, scores and forward time"]
    F["Verified local experiment bundles"] --> D
    F --> G["Evaluation metrics and analytics"]
    E --> A
    G --> A
```

| Layer | Technology and role |
| --- | --- |
| Interface | React 19 and TypeScript render the dashboard. Vite builds assets, Tailwind CSS styles the UI, and Recharts renders research charts. |
| Local API | FastAPI and Uvicorn serve predictions, experiment data, and the built frontend. Pillow decodes uploads and NumPy prepares pixel arrays. |
| Model runtime | TensorFlow 2.20.0 and Keras 3.13.2 run trained Keras models on the Windows CPU. |
| Training and evaluation | Colab Tesla T4 trains models, Google Drive stores resumable checkpoints, and scikit-learn computes classification metrics. |

[System details and input contract](docs/ARCHITECTURE.md) · [Split methodology and full reproduction](docs/PHASE4_RESEARCH.md)

## Research results

All three models share the same held-out partition within each experiment. Accuracy and F1 are percentages. CPU times are milliseconds from the matched Windows run.

| Model | QUICK accuracy | QUICK macro F1 | QUICK CPU median / p95 | FULL accuracy | FULL macro F1 | FULL weighted F1 | FULL CPU median / p95 | FULL model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Optimized Custom CNN | 93.36% | 93.48% | 26.16 / 27.96 | **98.27%** | **98.00%** | **98.27%** | **26.01 / 27.18** | **4.99 MB** |
| MobileNetV2 | 92.65% | 92.66% | 93.49 / 95.15 | 97.93% | 97.40% | 97.93% | 87.63 / 92.02 | 9.83 MB |
| ResNet50 | 94.07% | 94.05% | 168.06 / 182.20 | 97.89% | 97.60% | 97.90% | 172.00 / 198.65 | 95.34 MB |

The original QUICK CNN scored **38.91% accuracy** and **38.74% macro F1** on the original QUICK test split. The optimized FULL CNN led the FULL held-out accuracy comparison and had the smallest export and lowest latency on the measured CPU.

| Architecture | QUICK → FULL accuracy on the same 1,686 images | Difference | 95% group-bootstrap interval | FULL accuracy / macro F1 on the 1,743-image documented-leaf subset |
| --- | --- | ---: | ---: | ---: |
| Custom CNN | 93.36% → 98.28% | +4.92 pp | +3.68 to +6.20 pp | 98.91% / 95.78% |
| MobileNetV2 | 92.65% → 97.92% | +5.28 pp | +4.03 to +6.62 pp | 98.34% / 92.45% |
| ResNet50 | 94.07% → 97.27% | +3.20 pp | +2.25 to +4.16 pp | 97.76% / 95.34% |

The documented-leaf subset covers **355 groups** and **25 supported classes** from PlantVillage. Both the dataset size and training schedule changed, so the paired comparison measures their combined effect. Earlier QUICK test inspection makes the shared-test findings exploratory.

The benchmark covers image preparation and synchronized inference on an Intel Core 5 210H. It uses batch size one, the same three JPEGs, five warm-up runs, and 30 timed runs per model. The app displays the forward-pass time measured for the selected image. Browser or cloud latency needs its own measurement.

## Run on Windows

Install [64-bit Python 3.11 or 3.12](https://www.python.org/downloads/windows/), [Node.js 22.12+ with npm](https://nodejs.org/en/download), and the Windows runtime listed in the [TensorFlow installation guide](https://www.tensorflow.org/install/pip). Open the clone in PowerShell.

```powershell
git clone https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI.git
Set-Location AgroVision-AI
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
.\Start_AgroVision.cmd
```

The launcher prints the actual local URL, normally `http://127.0.0.1:8000/`. The API schema is available at `/docs`. Setup needs internet access to install dependencies. After setup, the application uses local files and the installed Windows CPU runtime.

A fresh source clone shows Keras models as unavailable until you import a trusted evaluated bundle. Use your own notebook exports or a private bundle supplied by the maintainer, and verify its SHA-256. The public QUICK and FULL CNN ONNX assets run in the browser edition.

```powershell
Get-FileHash -Algorithm SHA256 .\downloads\full-63a0a0dd0ce760a2-cumulative.zip
.\scripts\import_artifacts.ps1 -Archive .\downloads\full-63a0a0dd0ce760a2-cumulative.zip
```

Import each snapshot you want to use. With both QUICK and FULL installed, the toolbar switches experiments without restarting. Set the startup default by passing `quick-57dd22e00b33561e` or `full-63a0a0dd0ce760a2` to `python -m backend.app.import_bundle --select` from the virtual environment.

### Development and tests

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Development
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m pytest -q backend/tests
```

Run `.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app` and, in a second terminal, `npm.cmd --prefix frontend run dev`. The Vite proxy uses the FastAPI port in `AGROVISION_API_PORT` when set. The test suite covers image validation, artifact import, and experiment selection. Real-model checks use installed evaluated snapshots.

## Training reproducibility

- **QUICK** uses the [initial Colab notebook](training/plant_disease_training.ipynb), followed by [Phase 2](docs/PHASE2_COLAB.md) and [Phase 3](docs/PHASE3_COLAB.md) to reproduce the architecture comparison and optimized CNN.
- **FULL** uses the [Phase 4 notebook](training/agrovision_phase4_full_colab.ipynb) and its privately retained companion archive with the exact frozen QUICK reference. The [Phase 4 protocol](docs/PHASE4_RESEARCH.md) describes the matching source archive, split checks, and checkpoint selection.
- In the notebook, select a Tesla T4 runtime and store optional Kaggle credentials in Colab Secrets. Keep one process per run and preserve epoch journals in Drive when resuming.

## Online edition

The [Vercel demo](https://agrovision-ai-jade.vercel.app/) runs the optimized Custom CNN for both QUICK and FULL with ONNX Runtime Web. Images stay on the device. All six models appear in research analytics. MobileNetV2 and ResNet50 remain available for local inference while their pretrained weight rights are reviewed. [Six-model parity and latency](docs/BROWSER_MODEL_VERIFICATION.md) · [Publication rights](docs/ONLINE_MODEL_RIGHTS.md)

## Limitations and author

The trained models classify a predefined set of crop conditions. PlantVillage’s controlled backgrounds and incomplete leaf identifiers limit what the benchmark says about field images, unfamiliar crops, and visibly similar conditions. A softmax score expresses the model’s ranking among known classes. AgroVision AI is an academic classifier. Seek independent field assessment for diagnosis and treatment decisions.

**Shivam Kumar** · B.Tech Computer Science and Engineering · Dev Bhoomi Uttarakhand University. [GitHub profile](https://github.com/Shivam-Kumar-Tiwari)

[PlantVillage benchmark](https://doi.org/10.3389/fpls.2016.01419) · [MobileNetV2](https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html) · [ResNet](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) · [Keras transfer learning](https://keras.io/guides/transfer_learning/)

The [MIT license](LICENSE) covers original project code. Refer to the [third-party notices](THIRD_PARTY_NOTICES.md) for datasets, weights, dependencies, and assets.
