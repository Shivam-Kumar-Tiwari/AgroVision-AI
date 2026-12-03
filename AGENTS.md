# AgroVision AI

- Use `PLAN.md` and `TASKS.md` for project context. Update the checkpoint after milestones.
- Prioritize real evaluation and prediction. A missing model or experiment appears as unavailable.
- Train in Colab by default. Windows runs CPU inference in the project virtual environment.
- Use original PlantVillage color images and share one immutable manifest among models in each experiment. Apply source leaf grouping and exact decoded-pixel deduplication before splitting.
- Inference takes orientation-corrected RGB pixels resized with Pillow bilinear interpolation. Keras models embed architecture-specific preprocessing and expose a float32 softmax.
- The deployment bundle uses a versioned file manifest. Keep uploaded prediction images in memory and keep credentials and generated binaries out of source control.
- Preserve the CPU Quick fallback as its own reproducible experiment. A different archive, mode, or split receives a separate experiment identifier.
- The production FastAPI process serves the compiled frontend at the same loopback address. Vite has a local API proxy for frontend development.
- Phase 2 keeps the original MobileNetV2 byte-for-byte and uses Keras 3.13.2 for compatible deserialization of all three exports. Compare latency with the same local CPU protocol.
- Phase 3 preserves the shared split and the two transfer-model exports. Keep the archived CNN available in research analytics. Store the optimized CNN CPU benchmark under its training run identifier.
- Phase 4 uses an independent FULL bundle anchored to the immutable QUICK partitions. Lock the validation winner before scoring any held-out image. Keep the QUICK pointer active until real FULL exports pass isolated verification and local CPU benchmarking.
