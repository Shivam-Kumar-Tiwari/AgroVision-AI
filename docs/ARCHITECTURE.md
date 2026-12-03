# AgroVision AI architecture

```mermaid
flowchart LR
    A[PlantVillage color images] --> B[Validate, deduplicate and group]
    B --> C[Immutable train, validation and test manifest]
    C --> D[Fit and select checkpoint]
    D --> E[Held-out evaluation and deployment bundle]
    E --> F[Verify and register QUICK and FULL snapshots]
    G[Browser image upload] --> H[FastAPI RGB decode and resize]
    F --> I[Keras CPU model]
    H --> I
    I --> J[Class mapping and ranked probabilities]
    F --> K[Evaluation API and analytics]
```

## Data and training

- Each row contains a relative image path, source class, decoded RGB SHA-256, leaf group and partition. Exact duplicates and mapped source leaves stay together.
- The release preserves QUICK and FULL as separately addressed immutable snapshots. FULL retains QUICK assignments and reserves new documented leaf groups. Partition identities are recorded as manifest checksums.
- All networks accept 224 × 224 RGB float32 values from 0 to 255. Normalization is embedded. The notebook and API use Pillow orientation correction and bilinear resizing.
- Augmentation is active during fitting. FULL selects checkpoints on validation loss within a stage and then on validation macro F1 across stages. The exported float32 graph is evaluated on held-out images.

## Local deployment

- Import validates a trusted ZIP against the version-one manifest, checks stored model and dataset metadata, then performs a CPU prediction. A pointer changes only after successful staging.
- React reads the installed experiment catalog and sends the selected experiment ID with model, metrics and prediction requests. Each request resolves one versioned directory. The lazy CPU registry retains at most two models across both experiments.
- The upload limit is 10 MiB and the decoded image cap is 20 megapixels. The payload is processed transiently.
- Searchable disease references are stored separately from the model’s class map. Confusion and classification reports remain indexed by the trained class order.
- The repeated CPU benchmark includes RGB preprocessing and a synchronized forward call. The prediction endpoint measures the model forward call only.

## Operational boundaries

The web server listens on loopback. Trusted ZIPs can be transported from Colab by a local file. After dependency installation, the local filesystem supplies the frontend, weights, metrics, samples and disease catalog. The default reference can be rolled back to the registered QUICK snapshot without copying weights.
