# Phase 2 Colab run

1. Open `training/agrovision_phase2_colab.ipynb` in Google Colab. Select **Runtime → Change runtime type → T4 GPU**.
2. In the Colab **Files** sidebar, upload `deliverables/AgroVision_AI_Phase2_Colab.zip` as `/content/AgroVision_AI_Phase2_Colab.zip`. Keep the ZIP intact. The notebook can also be opened from the copy inside this ZIP.
3. In section **1**, keep `MODE = "QUICK"`, `ALLOW_CPU = False`, `RESUME = True`, and `MOUNT_DRIVE = True`. Authorize the Drive mount to preserve checkpoints and exports. Leave `DATASET_ZIP` and `DATASET_COLOR_ROOT` empty for automatic Kaggle download. If Kaggle requests access, enable the Colab secret `KAGGLE_API_TOKEN`. As an alternative, upload the original `plantvillage.zip` from the local workspace’s `.cache` folder to Drive or Colab and set `DATASET_ZIP` to its absolute Colab path.
4. Execute sections **1–6** in order. Section 2 must show experiment `quick-57dd22e00b33561e` with 7,855 train, 1,686 validation and 1,686 test images. Section 3 must verify all 11,227 RGB hashes. The original class order and 38-class coverage are checked. No partition is recreated.
5. Execute **7** for Custom CNN and download `quick-57dd22e00b33561e-through-custom_cnn.zip` as soon as it completes. Then execute **8** for ResNet50 and download `quick-57dd22e00b33561e-through-resnet50.zip`. Section **9** displays the measured scores and plots. Both exports retain the original MobileNetV2 unchanged.

With Drive mounted, find the exports and recovery checkpoints under `MyDrive/AgroVision/quick-57dd22e00b33561e/`. On a new runtime, upload the kit again, rerun sections 1–6 and resume the unfinished model. Leave the runtime framework and precision settings the same to reuse its saved checkpoints.

## Local import

Run this from the repository root after downloading the final cumulative ZIP to Downloads. For an interim import, use the `through-custom_cnn.zip` filename.

```powershell
.\scripts\import_artifacts.ps1 -Archive "$env:USERPROFILE\Downloads\quick-57dd22e00b33561e-through-resnet50.zip"
.\scripts\benchmark_cpu.ps1
.\scripts\start.ps1
```

The importer verifies checksums and runs actual CPU inference before switching snapshots. Model comparison and Analytics read the active experiment. The original application and deliverables are in the Phase 1 backup. The baseline trained on CPU and the new models trained on T4. Use the repeated local CPU benchmark to compare deployment latency across all models.

The submitted Phase 2 notebook includes the restored `write_json` helper in section 6. The local deployment pins Keras 3.13.2 to load the Colab exports alongside the original MobileNetV2.
