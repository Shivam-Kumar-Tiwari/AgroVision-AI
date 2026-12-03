"""Verify downloaded Phase 4 files and construct a cumulative bundle for staging."""
import argparse
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from backend.app.config import ARTIFACTS, INPUT_SPEC, MODEL_NAMES, ROOT
from backend.app.import_bundle import MAX_UNPACKED, check_path, import_bundle
from backend.app.services.artifacts import MODEL_FILES, active_bundle, read_json

FULL = "full-63a0a0dd0ce760a2"
TRANSFORMS = {
    "custom_cnn": "rgb_zero_to_one", "mobilenetv2": "rgb_minus_one_to_one",
    "resnet50": "bgr_subtract_imagenet_mean",
}
SPLITS = {"train": 37352, "validation": 8435, "test": 8497}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def archive_for(downloads, model_id):
    stem = f"{FULL}-{model_id}"
    candidates = [p for p in downloads.glob(f"{stem}*.zip")
                  if re.fullmatch(re.escape(stem) + r"(?: ?\(\d+\))?\.zip", p.name)]
    if not candidates:
        raise FileNotFoundError(f"{stem}.zip is missing from {downloads}")
    return max(candidates, key=lambda p: p.stat().st_mtime_ns)


def verify_archive(archive, model_id):
    entries = archive.infolist()
    names = [entry.filename for entry in entries]
    require(len(names) == len(set(names)) and sum(e.file_size for e in entries) < MAX_UNPACKED,
            f"Unexpected archive structure for {model_id}")
    manifest = json.loads(archive.read("manifest.json"))
    files = manifest["files"]
    require(manifest["schema_version"] == 1 and manifest["experiment_id"] == FULL
            and set(files) == set(names) - {"manifest.json"}, f"Invalid manifest for {model_id}")
    require({name for name in files if name.startswith("models/")} ==
            {f"models/{model_id}/{name}" for name in MODEL_FILES}, f"Unexpected model files for {model_id}")
    for name, expected in files.items():
        check_path(name)
        with archive.open(name) as source:
            require(hashlib.file_digest(source, "sha256").hexdigest() == expected, f"Hash mismatch: {name}")
    return files


def verify_dataset(archive, files, quick):
    metadata = json.loads(archive.read("dataset/dataset_metadata.json"))
    full = json.loads(archive.read("dataset/split_manifest.json"))
    old = read_json(quick / "dataset/split_manifest.json")
    quick_meta = read_json(quick / "dataset/dataset_metadata.json")
    classes = metadata["class_names"]
    require(len(classes) == len(set(classes)) == 38 and len({c.split("___")[0] for c in classes}) == 14
            and metadata["class_count"] == 38 and metadata["species_count"] == 14
            and classes == quick_meta["class_names"], "Changed class index or species count")
    require(metadata["experiment_id"] == FULL and metadata["mode"] == "FULL" and
            metadata["split_sha256"] == files["dataset/split_manifest.json"] and
            FULL == "full-" + metadata["split_sha256"][:16]
            and file_digest(quick / "dataset/split_manifest.json") == metadata["quick_split_sha256"]
            and metadata["quick_experiment_id"] == quick_meta["experiment_id"], "Dataset identity mismatch")
    expected_counts = {"benchmark_images": 54306, "raw_images": 54305, "valid_images": 54305,
                       "selected_images": 54284, "exact_duplicates_removed": 21, "invalid_images": 0,
                       "conflicting_group_images_removed": 0, "cross_label_duplicate_hashes": 0,
                       "quick_assignments_preserved": 11227}
    require(all(metadata[key] == value for key, value in expected_counts.items()) and
            len(full) == expected_counts["selected_images"] and len(old) == expected_counts["quick_assignments_preserved"],
            "Wrong corpus counts")
    require(Counter(r["split"] for r in full) == metadata["split_counts"] == SPLITS, "Wrong FULL partitions")
    by_path = {r["path"]: r for r in full}
    require(len(by_path) == len({r["sha256_rgb"] for r in full}) == len(full), "Duplicate path or decoded image")
    groups = defaultdict(set)
    leaves = defaultdict(set)
    for row in full:
        groups[row["group"]].add(row["split"])
        for leaf in row["source_leaf_ids"]:
            leaves[leaf].add(row["split"])
    require(all(len(splits) == 1 for splits in (*groups.values(), *leaves.values())), "A group crosses partitions")
    for row in old:
        actual = by_path[row["path"]]
        require(all(actual[field] == row[field] for field in ("split", "sha256_rgb", "class_id")),
                f"QUICK assignment or RGB hash changed: {row['path']}")
    quick_groups = {by_path[r["path"]]["group"] for r in old}
    shared = {r["path"] for r in full if r["shared_test"]}
    independent = [r for r in full if r["independent_test"]]
    require(shared == {r["path"] for r in old if r["split"] == "test"} and len(shared) == 1686,
            "Shared test changed")
    require(len(independent) == 1743 and {r["class_id"] for r in independent} == set(metadata["independent_test_classes"])
            and len({r["class_id"] for r in independent}) == 25
            and len({r["group"] for r in independent}) == metadata["independent_test_groups"] == 355
            and metadata["test_subsets"] == {"shared_test": 1686, "independent_test": 1743},
            "Independent test counts changed")
    for row in full:
        seen = row["group"] in quick_groups
        require(row["quick_group_seen"] == seen and row["source_leaf_mapped"] == bool(row["source_leaf_ids"])
                and row["independent_test"] == (row["split"] == "test" and not seen and row["source_leaf_mapped"]),
                "Inconsistent known-leaf flags")
    counts = Counter((r["class_id"], r["split"]) for r in full)
    distribution = json.loads(archive.read("dataset/class_distribution.json"))
    require([r["class_id"] for r in distribution] == classes and
            all(row[split] == counts[row["class_id"], split] > 0 for row in distribution for split in SPLITS),
            "Class supports do not agree with the manifest")
    return metadata, full


def verify_rgb(color_root, full, archive):
    from training.phase4.phase4_data import inspect_rgb
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = (color_root / row["path"] for row in full)
        for row, checksum in zip(full, pool.map(inspect_rgb, paths), strict=True):
            require(checksum == row["sha256_rgb"], f"Source RGB hash changed: {row['path']}")
    by_path = {row["path"]: row for row in full}
    for sample in json.loads(archive.read("dataset/samples.json")):
        row = by_path[sample["source"]]
        require(row["shared_test"] and row["class_id"] == sample["class_id"] and
                (color_root / row["path"]).read_bytes() == archive.read(f"dataset/samples/{sample['filename']}"),
                f"Held-out sample mismatch: {sample['filename']}")


def verify_scores(metrics, matrix, report, labels, predictions, classes):
    n = len(classes)
    predictions = np.asarray(predictions)
    require(predictions.shape == labels.shape and predictions.dtype.kind in "iu"
            and np.all((0 <= predictions) & (predictions < n)), "Invalid prediction labels")
    actual = np.bincount(labels * n + predictions, minlength=n * n).reshape(n, n)
    support, calls, correct = actual.sum(axis=1), actual.sum(axis=0), actual.diagonal()
    require(matrix["class_names"] == classes and np.array_equal(matrix["matrix"], actual), "Confusion matrix mismatch")
    precision, recall = correct / np.maximum(calls, 1), correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(support + calls, 1)
    present = support > 0
    expected = {"accuracy": correct.sum() / len(labels)}
    for name, values in (("precision", precision), ("recall", recall), ("f1", f1)):
        expected[f"macro_{name}"] = values[present].mean()
        expected[f"weighted_{name}"] = np.average(values, weights=support)
    for key, value in expected.items():
        require(math.isclose(metrics[key], value, abs_tol=1e-10), f"Reported {key} cannot be reproduced")
    for i, label in enumerate(classes):
        values = {"precision": precision[i], "recall": recall[i], "f1-score": f1[i], "support": support[i]}
        require(all(math.isclose(report[label][key], value, abs_tol=1e-10) for key, value in values.items()),
                f"Per-class results differ: {label}")
    require(metrics["test_samples"] == len(labels), "Test sample count mismatch")


def paired_bounds(delta, groups):
    _, indices = np.unique(groups, return_inverse=True)
    counts = np.bincount(indices)
    totals = np.bincount(indices, weights=delta)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(counts), size=(2000, len(counts)))
    return np.quantile(totals[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975])


def verify_model(archive, model_id, dataset, rows, quick):
    def load(name):
        return json.loads(archive.read(f"models/{model_id}/{name}.json"))

    metadata, classes = load("metadata"), load("class_names")
    require(metadata["input"] == INPUT_SPEC and metadata["embedded_transform"] == TRANSFORMS[model_id] and
            metadata["model_id"] == model_id and metadata["experiment_id"] == FULL
            and metadata["split_sha256"] == dataset["split_sha256"] and classes == dataset["class_names"]
            and metadata["class_names"] == classes and metadata["runtime"]["keras"] == "3.13.2",
            f"Model contract differs for {model_id}")
    from io import BytesIO
    payload = archive.read(f"models/{model_id}/model.keras")
    with ZipFile(BytesIO(payload)) as keras:
        require(json.loads(keras.read("config.json")) == metadata["architecture_config"], "Architecture config mismatch")
    metrics, history = load("metrics"), load("history")
    require(len(payload) == round(metrics["model_size_mb"] * 1e6), "Model size mismatch")
    lock = metadata["validation_selection"]
    winner, candidates = lock["winner"], lock["validation_candidates"]
    require(lock["run_id"] == metadata["training_run_id"] and lock["config"]["model_id"] == model_id
            and lock["config"]["split_sha256"] == dataset["split_sha256"]
            and [r["epoch"] for r in history] == list(range(1, len(history) + 1))
            and len(history) == metadata["epochs_completed"]
            and winner == max(candidates, key=lambda c: (c["macro_f1"], -c["val_loss"])),
            "Validation checkpoint selection does not match the export")
    for candidate in candidates:
        best = min((r for r in history if r["stage"] == candidate["stage"]), key=lambda r: (r["val_loss"], r["epoch"]))
        require(candidate["epoch"] == best["stage_epoch"] and candidate["val_loss"] == best["val_loss"]
                and candidate["checkpoint_sha256"] == best["checkpoint_sha256"]
                and (candidate != winner or best["epoch"] == metadata["best_epoch"]),
                "A candidate did not use its stage's minimum validation loss")
    require(metadata["best_stage"] == winner["stage"] and all(
        math.isfinite(row[key]) and row[key] >= 0
        for row in history for key in ("accuracy", "loss", "val_accuracy", "val_loss", "seconds")
    ) and math.isclose(metrics["training_seconds"], sum(r["seconds"] for r in history)), "Invalid training history")
    test = [r for r in rows if r["split"] == "test"]
    lookup = {c: i for i, c in enumerate(classes)}
    true = np.array([lookup[row["class_id"]] for row in test])
    research = metrics["research"]
    full = np.asarray(research["full_predictions"])
    verify_scores(metrics, load("confusion_matrix"), load("classification_report"), true, full, classes)
    for subset in ("shared_test", "independent_test"):
        mask = np.array([r[subset] for r in test])
        result = research[subset]
        verify_scores(result, result["confusion_matrix"], result["classification_report"], true[mask], full[mask], classes)
        if subset == "shared_test":
            reference = research["quick_shared_test"]
            paired = research["paired_shared_test"]
            previous = quick / "models" / model_id
            require(file_digest(previous / "model.keras") == paired["quick_model_sha256"], "Paired QUICK weights differ")
            archived = read_json(previous / "metrics.json")
            require(all(math.isclose(reference[key], archived[key], abs_tol=1e-10) for key in ("accuracy", "macro_f1")),
                    "Paired QUICK results differ from the archived scores")
            quick_pred = np.asarray(paired["quick_predictions"])
            verify_scores(reference, reference["confusion_matrix"], reference["classification_report"], true[mask], quick_pred, classes)
            delta = (full[mask] == true[mask]).astype(int) - (quick_pred == true[mask]).astype(int)
            require(paired["full_only_correct"] == int((delta == 1).sum())
                    and paired["quick_only_correct"] == int((delta == -1).sum())
                    and math.isclose(paired["accuracy_delta"], delta.mean(), abs_tol=1e-10), "Paired counts differ")
            interval = paired_bounds(delta, [r["group"] for r in test if r["shared_test"]])
            require(np.allclose(interval, [paired["accuracy_delta_ci"][k] for k in ("lower", "upper")], atol=1e-10, rtol=0),
                    "Paired interval cannot be reproduced")
    print(f"Verified {model_id} | {metrics['accuracy']:.2%} accuracy | {metrics['macro_f1']:.2%} macro F1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--color-root", type=Path, help="Also rehash all source RGB images and the held-out samples.")
    args = parser.parse_args()
    quick = next((ARTIFACTS / "runs").glob("quick-57dd22e00b33561e-6d0ba8ac3d7d"))
    args.stage.mkdir(parents=True, exist_ok=True)
    target = args.stage / f"{FULL}-cumulative.zip"
    with NamedTemporaryFile(dir=args.stage, suffix=".pending", delete=False) as pending:
        tmp = Path(pending.name)
    try:
        combined = {}
        with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=1) as out:
            for model_id in MODEL_NAMES:
                path = archive_for(args.downloads, model_id)
                print(f"Checking {path.name} | SHA-256 {file_digest(path)}", flush=True)
                with ZipFile(path) as archive:
                    files = verify_archive(archive, model_id)
                    current = {name: sha for name, sha in files.items() if name.startswith("dataset/")}
                    if not combined:
                        common = current
                        dataset, rows = verify_dataset(archive, files, quick)
                        reference = ROOT / ".cache" / "phase4-audit" / FULL / "bundle/dataset/split_manifest.json"
                        if reference.is_file():
                            require(file_digest(reference) == dataset["split_sha256"], "The audited FULL split differs")
                        if args.color_root:
                            verify_rgb(args.color_root, rows, archive)
                            print(f"Rehashed {len(rows):,} source images and checked all shipped sample bytes", flush=True)
                    require(current == common, "Dataset files differ between cloud sessions")
                    verify_model(archive, model_id, dataset, rows, quick)
                    for name, sha in files.items():
                        if name not in combined:
                            with archive.open(name) as source, out.open(name, "w") as dest:
                                shutil.copyfileobj(source, dest)
                            combined[name] = sha
            out.writestr("manifest.json", json.dumps({"schema_version": 1, "experiment_id": FULL, "files": combined}, sort_keys=True))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    root = args.stage / "artifacts"
    identifier, models = import_bundle(target, artifact_root=root, verify_model=True)
    require(identifier == FULL and set(models) == set(MODEL_NAMES), "The staged import lacks a FULL model")
    print(f"All three models passed the official import and real CPU inference in {active_bundle(root)}")
    print(f"{target} | SHA-256 {file_digest(target)}")


if __name__ == "__main__":
    main()
