# AgroVision AI implementation plan

1. Prepare a self-contained Colab notebook, then start Quick MobileNetV2 training on a free GPU.
2. Build and test the Windows CPU prediction API, artifact import, and detection UI while training runs.
3. Produce the editable report, PDF, slides, and viva guide. Include real screenshots and incorporate measured results once an experiment is imported.
4. Run the remaining comparison models on the same frozen split as resources permit. Add analytics and the disease library before optional scan history.

The academic proposal anchors the model family, RGB input, 224 × 224 resolution, 70/15/15 split, optimizer, and evaluation goals. The project brief governs execution and deliverables.

The original MobileNetV2 and both Colab models use the frozen Quick split. See `TASKS.md` for the experiment identifier, measurements and verification status.

Phase 3 compares a longer scratch-trained baseline with a four-block scratch CNN on that same manifest. A validation-selected winner is evaluated once in Colab. Local staging verification precedes activation, benchmarking and updates to the application and academic documents.

The four-block CNN is active after passing the Phase 3 validation and CPU compatibility gates. The original CNN remains a research baseline. See `TASKS.md` for measured results and verification.

Phase 4 freezes a separate FULL split anchored to every QUICK assignment. Compare the three validation-selected FULL models against QUICK on the same shared test images, and report the full test and novel documented-group test separately. The Colab workflow and audit are in `docs/PHASE4_RESEARCH.md`. After the cloud exports arrive, verify them in isolation and benchmark on the local CPU before changing the active deployment, experiment selector or academic deliverables.

The six verified model snapshots now share the release CPU benchmark protocol. FULL is the default and QUICK is selectable or restorable by CLI. The submission contains the built frontend, both snapshots, the archived original CNN, reproducibility files and the rendered academic deliverables. A clean Windows extraction passed first installation, the one-click offline restart and real predictions with both experiments.

The GitHub source copy uses a clean Windows setup and a model-free CI run. Publish weights and the companion training ZIP as separate release assets, with the checksums in the README.
