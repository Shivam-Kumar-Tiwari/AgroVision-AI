"""Evaluate locked FULL models and publish bundles accepted by the existing importer."""
import json
import shutil
import sys
import time
import uuid
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import keras
import numpy as np
import sklearn
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from phase4_data import file_sha256, json_bytes, read_json, write_json
from phase4_training import MODEL_NAMES, deployment_model, make_dataset, pixels, valid_checkpoint

INPUT_SPEC = {
    "shape": [224, 224, 3], "color": "RGB", "range": [0, 255], "resize": "pillow_bilinear",
    "orientation": "exif_transpose", "preprocessing_embedded": True,
}
TRANSFORMS = {
    "custom_cnn": "rgb_zero_to_one", "mobilenetv2": "rgb_minus_one_to_one", "resnet50": "bgr_subtract_imagenet_mean",
}
MODEL_FILES = {"model.keras", "metadata.json", "class_names.json", "metrics.json", "history.json",
               "confusion_matrix.json", "classification_report.json"}
DATASET_FILES = ("dataset_metadata.json", "split_manifest.json", "class_distribution.json", "training_config.json", "samples.json")
BOOTSTRAP_REPEATS = 2000


def truth_for(records, classes):
    index = {label: i for i, label in enumerate(classes)}
    return np.array([index[row["class_id"]] for row in records], dtype=np.int32)


def predict_indices(model, root, records, classes, batch_size):
    stream = make_dataset(root, records, classes, batch_size)
    scores = np.asarray(model.predict(stream, verbose=0))
    if (scores.shape != (len(records), len(classes)) or scores.dtype != np.float32 or not np.isfinite(scores).all()
            or (scores < 0).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Evaluated model did not return a valid float32 probability vector for every image.")
    return scores.argmax(axis=1)


def cluster_interval(values, groups, repetitions=BOOTSTRAP_REPEATS):
    values = np.asarray(values)
    if not len(values):
        return None
    _, indices = np.unique(groups, return_inverse=True)
    counts = np.bincount(indices)
    if len(counts) < 2:
        return None
    totals = np.bincount(indices, weights=values)
    rng = np.random.default_rng(42)
    draws = np.empty(repetitions)
    for i in range(repetitions):
        sample = rng.integers(0, len(counts), len(counts))
        draws[i] = totals[sample].sum() / counts[sample].sum()
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"lower": float(low), "upper": float(high), "level": 0.95, "method": "group bootstrap percentile",
            "groups": len(counts), "replicates": repetitions}


def score_subset(true, predicted, records, classes):
    if not len(true):
        return {"status": "unavailable", "test_samples": 0}
    labels = np.arange(len(classes))
    present = np.unique(true)
    metrics = {"status": "measured", "test_samples": len(true), "accuracy": float(np.mean(true == predicted)),
               "class_indices_scored": present.tolist(),
               "accuracy_ci": cluster_interval(true == predicted, [r["group"] for r in records])}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            true, predicted, average=average, labels=present, zero_division=0)
        metrics.update({f"{average}_precision": float(precision), f"{average}_recall": float(recall),
                        f"{average}_f1": float(f1)})
    report = classification_report(true, predicted, labels=labels, target_names=classes,
                                   zero_division=0, output_dict=True)
    report["accuracy"] = metrics["accuracy"]
    for average in ("macro", "weighted"):
        report[f"{average} avg"] = {
            "precision": metrics[f"{average}_precision"], "recall": metrics[f"{average}_recall"],
            "f1-score": metrics[f"{average}_f1"], "support": len(true),
        }
    return {
        **metrics,
        "confusion_matrix": {"class_names": classes, "matrix": confusion_matrix(true, predicted, labels=labels).tolist()},
        "classification_report": report,
    }


def benchmark(model, image, device, gpu):
    with tf.device("/GPU:0" if gpu else "/CPU:0"):
        samples = []
        for index in range(35):
            start = time.perf_counter()
            model(pixels(str(image))[None, ...], training=False).numpy()
            if index >= 5:
                samples.append((time.perf_counter() - start) * 1000)
    return {"device": device, "device_type": "GPU" if gpu else "CPU", "batch_size": 1,
            "includes_image_preprocessing": True, "warmups": 5, "runs": 30,
            "median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95))}


def evaluate_locked(model_id, experiment, scratch, root, rows, dataset_metadata, quick_bundle, device, gpu):
    destination = experiment / "bundle" / "models" / model_id
    if destination.exists():
        if not all((destination / name).is_file() for name in MODEL_FILES):
            raise ValueError(f"Incomplete published model directory: {destination}")
        return read_json(destination / "metrics.json")
    selection_path = experiment / "training" / model_id / "heldout_selection.json"
    if not selection_path.is_file():
        raise RuntimeError(f"Run validation-based training and checkpoint selection for {model_id} first.")
    selection = read_json(selection_path)
    config, winner = selection["config"], selection["winner"]
    checkpoint = experiment / winner["checkpoint"]
    if not valid_checkpoint(checkpoint, winner):
        raise ValueError("The validation-locked checkpoint changed or is missing.")
    classes = dataset_metadata["class_names"]
    test = [row for row in rows if row["split"] == "test"]
    true = truth_for(test, classes)
    batch_size = min(config["batch_size"], 16)
    history = read_json(experiment / selection["history"])
    batch_size = min(batch_size, min(row["batch_size"] for row in history))
    local = scratch / f"evaluated-{model_id}.keras"
    model = deployment_model(model_id, winner["stage"], checkpoint, len(classes))
    model.save(local)
    predicted = predict_indices(model, root, test, classes, batch_size)
    full = score_subset(true, predicted, test, classes)
    timing = benchmark(model, root / test[0]["path"], device, gpu)
    parameter_count = model.count_params()
    del model
    counts = {}
    for subset in ("shared_test", "independent_test"):
        indices = np.asarray([i for i, row in enumerate(test) if row[subset]], dtype=int)
        records = [test[i] for i in indices]
        counts[subset] = score_subset(true[indices], predicted[indices], records, classes)
        if subset != "shared_test":
            continue
        keras.backend.clear_session()
        keras.mixed_precision.set_global_policy("float32")
        quick_path = quick_bundle / "models" / model_id
        reference = keras.models.load_model(quick_path / "model.keras", compile=False, safe_mode=True)
        quick_pred = predict_indices(reference, root, records, classes, batch_size)
        del reference
        quick = score_subset(true[indices], quick_pred, records, classes)
        correct_full = predicted[indices] == true[indices]
        correct_quick = quick_pred == true[indices]
        paired_delta = correct_full.astype(int) - correct_quick.astype(int)
        paired = {
            "accuracy_delta": float(paired_delta.mean()),
            "accuracy_delta_ci": cluster_interval(paired_delta, [r["group"] for r in records]),
            "full_only_correct": int((paired_delta == 1).sum()), "quick_only_correct": int((paired_delta == -1).sum()),
            "quick_model_sha256": file_sha256(quick_path / "model.keras"),
            "quick_archived_accuracy": read_json(quick_path / "metrics.json")["accuracy"],
            "quick_predictions": quick_pred.tolist(),
            "caveat": "Shared QUICK test images were examined before Phase 4; comparison is exploratory.",
        }
    metrics = {k: v for k, v in full.items() if k not in {"confusion_matrix", "classification_report"}}
    metrics.update({
        "parameters": parameter_count, "model_size_mb": local.stat().st_size / 1e6,
        "training_seconds": sum(row["seconds"] for row in history), "benchmark": timing,
        "research": {"schema_version": 4, "full_predictions": predicted.tolist(),
                     "full_prediction_order": "test rows in split_manifest.json order",
                     **counts, "quick_shared_test": quick, "paired_shared_test": paired},
    })
    metadata = {
        "schema_version": 1, "research_schema_version": 4, "model_id": model_id,
        "architecture": MODEL_NAMES[model_id], "model_variant": "four_block_cnn_full" if model_id == "custom_cnn" else model_id,
        "training_run_id": selection["run_id"], "experiment_id": dataset_metadata["experiment_id"],
        "input": INPUT_SPEC, "embedded_transform": TRANSFORMS[model_id],
        "class_count": len(classes), "class_names": classes, "training_mode": "FULL",
        "dataset_provenance": dataset_metadata["provenance"], "split_sha256": dataset_metadata["split_sha256"],
        "runtime": {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": keras.__version__,
                    "scikit_learn": sklearn.__version__, "device": device, "precision": config["fit_policy"]},
        "deployment_precision": "float32", "training_status": "trained", "evaluation_status": "evaluated",
        "best_epoch": next(row["epoch"] for row in history if row["stage"] == winner["stage"] and row["stage_epoch"] == winner["epoch"]),
        "best_stage": winner["stage"], "epochs_completed": len(history), "final_batch_size": history[-1]["batch_size"],
        "trained_from_scratch": model_id == "custom_cnn", "validation_selection": selection,
        "architecture_config": json.loads(model_config_json(local)),
    }
    # The existing Windows importer recognizes these filenames. Publish only a complete directory.
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(f".{model_id}.{uuid.uuid4().hex}.pending")
    pending.mkdir()
    shutil.copyfile(local, pending / "model.keras")
    if file_sha256(local) != file_sha256(pending / "model.keras"):
        raise OSError("Drive copy of evaluated model differs from the local model.")
    for name, value in {
        "metadata": metadata, "class_names": classes, "metrics": metrics, "history": history,
        "confusion_matrix": full["confusion_matrix"], "classification_report": full["classification_report"],
    }.items():
        write_json(pending / f"{name}.json", value)
    pending.rename(destination)
    print(f"{model_id}: FULL accuracy {metrics['accuracy']:.2%}, macro F1 {metrics['macro_f1']:.2%}")
    return metrics


def model_config_json(path):
    with ZipFile(path) as archive:
        return archive.read("config.json")


def export_bundle(experiment, model_ids=None):
    bundle = experiment / "bundle"
    dataset = bundle / "dataset"
    metadata = read_json(dataset / "dataset_metadata.json")
    complete = [key for key in MODEL_NAMES if all((bundle / "models" / key / file).is_file() for file in MODEL_FILES)]
    model_ids = complete if model_ids is None else list(model_ids)
    if not model_ids or not set(model_ids).issubset(complete):
        raise ValueError("Select only evaluated models with complete artifact folders.")
    paths = [dataset / name for name in DATASET_FILES]
    paths.extend(dataset / "samples" / item["filename"] for item in read_json(dataset / "samples.json"))
    for model_id in model_ids:
        paths.extend(bundle / "models" / model_id / name for name in sorted(MODEL_FILES))
    files = {file.relative_to(bundle).as_posix(): file_sha256(file) for file in paths}
    manifest = {"schema_version": 1, "experiment_id": metadata["experiment_id"], "files": files}
    suffix = model_ids[0] if len(model_ids) == 1 else "cumulative"
    exports = experiment / "exports"
    exports.mkdir(exist_ok=True)
    final = exports / f"{metadata['experiment_id']}-{suffix}.zip"
    pending = final.with_name(f".{final.name}.pending")
    with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for path in paths:
            archive.write(path, path.relative_to(bundle))
        archive.writestr("manifest.json", json_bytes(manifest))
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError("Export failed archive validation.")
    pending.replace(final)
    print("Download the ZIP from Google Drive:", final)
    return final
