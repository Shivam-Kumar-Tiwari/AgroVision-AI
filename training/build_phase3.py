"""Build a self-contained Colab notebook and a verified Phase 2 seed kit."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from build_phase2 import IMAGES

ROOT = Path(__file__).resolve().parents[1]
DELIVERY = ROOT / "deliverables"
NOTEBOOK = "agrovision_phase3_custom_cnn.ipynb"
KIT = "AgroVision_AI_Phase3_Colab.zip"
BASELINE_BACKUP = ROOT / "backups" / "AgroVision_Phase2_CustomCNN_Baseline.zip"

SETUP = '''# @title Phase 3 configuration
KIT_PATH = "/content/AgroVision_AI_Phase3_Colab.zip" # @param {type:"string"}
DATASET_ZIP = "" # @param {type:"string"}
DATASET_COLOR_ROOT = "" # @param {type:"string"}
TRAIN_FOUR_BLOCK = True # @param {type:"boolean"}
MAX_EPOCHS = 40 # @param {type:"integer"}
BATCH_SIZE = 32 # @param {type:"integer"}

import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import keras
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import tensorflow as tf
from google.colab import drive
from keras import layers
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score

if keras.__version__ != "3.13.2":
    raise RuntimeError("Use Keras 3.13.2 for the Windows importer. Run %pip install keras==3.13.2 in a new cell, restart the runtime, and rerun setup.")
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise RuntimeError("Select a Colab T4 GPU runtime before running this notebook.")
if not 1 <= MAX_EPOCHS <= 40 or BATCH_SIZE not in (8, 16, 32):
    raise ValueError("Choose 1–40 epochs and a batch size of 8, 16, or 32.")
device = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
print("Training device:", device, "| TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
drive.mount("/content/drive")
WORK = Path("/content/drive/MyDrive/AgroVision/Phase3-CustomCNN")
SCRATCH = Path("/content/agrovision-phase3")
SEED, SIZE = 42, (224, 224)
FIT_POLICY = "mixed_float16"

def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\\n").encode("utf-8")

def write_json(path, value, immutable=False):
    content = json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Locked file differs: {path}")
        return
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)

def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()
'''

LOAD_SEED = '''with zipfile.ZipFile(KIT_PATH) as package, package.open("phase2_seed.zip") as source:
    seed_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if seed_hash != EXPECTED_SEED:
        raise ValueError("The Phase 2 seed package does not match this notebook.")
    source.seek(0)
    with zipfile.ZipFile(source) as seed:
        manifest = json.loads(seed.read("manifest.json"))
        experiment_id = manifest["experiment_id"]
        bundle = SCRATCH / "phase2-seed"
        for relative, checksum in manifest["files"].items():
            parts = PurePosixPath(relative).parts
            if not parts or parts[0] not in {"dataset", "models"} or ".." in parts or "\\\\" in relative:
                raise ValueError(f"Unexpected seed path: {relative}")
            data = seed.read(relative)
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Corrupt seed artifact: {relative}")
            target = bundle.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or file_sha256(target) != checksum:
                target.write_bytes(data)

dataset_dir = bundle / "dataset"
dataset_metadata = json.loads((dataset_dir / "dataset_metadata.json").read_bytes())
split_path = dataset_dir / "split_manifest.json"
split_sha = file_sha256(split_path)
if split_sha != EXPECTED_SPLIT or split_sha != dataset_metadata["split_sha256"]:
    raise ValueError("Frozen split hash differs from Phase 2.")
rows = json.loads(split_path.read_bytes())
baseline = bundle / "models" / "custom_cnn"
baseline_metadata = json.loads((baseline / "metadata.json").read_bytes())
baseline_metrics = json.loads((baseline / "metrics.json").read_bytes())
class_names = json.loads((baseline / "class_names.json").read_bytes())
expected = {"train": 7855, "validation": 1686, "test": 1686}
if Counter(row["split"] for row in rows) != expected or len(set(class_names)) != 38:
    raise ValueError("Frozen split counts or class order are invalid.")
if dataset_metadata["class_names"] != class_names or any(
    {row["class_id"] for row in rows if row["split"] == split} != set(class_names)
    for split in expected
):
    raise ValueError("Frozen class coverage does not match the dataset.")
print(experiment_id, expected, "class count:", len(class_names))
'''

DATA_PIPELINE = '''class_to_index = {name: index for index, name in enumerate(class_names)}
by_split = {name: [row for row in rows if row["split"] == name] for name in expected}

def decode_leaf(path):
    with Image.open(os.fsdecode(path)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(rgb.resize(SIZE, Image.Resampling.BILINEAR), dtype=np.float32)

def make_dataset(split):
    records = by_split[split]
    paths = [str(color_root / row["path"]) for row in records]
    labels = [class_to_index[row["class_id"]] for row in records]
    stream = tf.data.Dataset.from_tensor_slices((paths, labels))
    if split == "train":
        stream = stream.shuffle(len(records), seed=SEED, reshuffle_each_iteration=True)

    @tf.autograph.experimental.do_not_convert
    def load(path, label):
        pixels = tf.numpy_function(decode_leaf, [path], tf.float32)
        pixels.set_shape((*SIZE, 3))
        return pixels, label

    return stream.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
'''

TRAIN = '''CANDIDATES = ["extended_baseline", "four_block_cnn"] if TRAIN_FOUR_BLOCK else ["extended_baseline"]
LEARNING_RATES = {"extended_baseline": 1e-3, "four_block_cnn": 5e-4}
EARLY_PATIENCE, LR_PATIENCE = 9, 3
RUN_CONFIG = {
    "protocol": "phase3-cnn-v1", "split_sha256": split_sha, "candidates": CANDIDATES,
    "max_epochs": MAX_EPOCHS, "batch_size": BATCH_SIZE, "seed": SEED, "learning_rates": LEARNING_RATES,
    "early_patience": EARLY_PATIENCE, "lr_patience": LR_PATIENCE, "precision": FIT_POLICY,
    "keras_version": keras.__version__, "tensorflow_version": tf.__version__,
}
run_id = hashlib.sha256(json_bytes(RUN_CONFIG)).hexdigest()[:12]
run = WORK / experiment_id / run_id
write_json(run / "config.json", RUN_CONFIG, immutable=True)

def make_model(variant):
    deeper = variant == "four_block_cnn"
    inputs = keras.Input((*SIZE, 3), dtype="float32")
    x = keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED, dtype="float32"),
        layers.RandomRotation(0.04, seed=SEED + 1, dtype="float32"),
        layers.RandomZoom(0.08, seed=SEED + 2, dtype="float32"),
    ], name="augmentation")(inputs)
    x = layers.Rescaling(1 / 255.0, dtype="float32")(x)
    filters = (32, 64, 128, 256) if deeper else (32, 64, 128)
    for block, count in enumerate(filters):
        for convolution in range(2 if deeper else 1):
            stride = 2 if block == 0 and convolution == 0 else 1
            x = layers.Conv2D(count, 3, padding="same", strides=stride, use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    if deeper:
        x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35 if deeper else 0.25, seed=SEED + 3)(x)
    outputs = layers.Dense(38, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name=variant)

def checkpoint(directory, epoch):
    return directory / f"epoch-{epoch:03d}.keras"

def best_epoch(history):
    return min(history, key=lambda row: (row["val_loss"], row["epoch"]))["epoch"]

class EpochJournal(keras.callbacks.Callback):
    def __init__(self, directory, history):
        super().__init__()
        self.directory, self.history = directory, history

    def on_epoch_begin(self, epoch, logs=None):
        self.started_at = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        completed = epoch + 1
        if not checkpoint(self.directory, completed).is_file():
            raise RuntimeError("Checkpoint was not saved before history commit.")
        self.history.append({
            "epoch": completed, "seconds": time.perf_counter() - self.started_at,
            **{name: float(value) for name, value in logs.items()},
        })
        write_json(self.directory / "history.json", self.history)
        keep = {completed, best_epoch(self.history)}
        for path in self.directory.glob("epoch-*.keras"):
            if int(path.stem.split("-")[1]) not in keep:
                path.unlink()

def train_candidate(variant):
    directory = run / variant
    directory.mkdir(parents=True, exist_ok=True)
    journal = directory / "history.json"
    history = json.loads(journal.read_bytes()) if journal.exists() else []
    if (directory / "fit_complete.json").exists():
        return directory, history
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    keras.mixed_precision.set_global_policy(FIT_POLICY)
    if history:
        start = history[-1]["epoch"]
        model = keras.models.load_model(checkpoint(directory, start), safe_mode=True)
        print(f"Resuming {variant} after epoch {start}.")
    else:
        start = 0
        model = make_model(variant)
        model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATES[variant]),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)

    if start < MAX_EPOCHS:
        model.fit(make_dataset("train"), validation_data=make_dataset("validation"),
                  initial_epoch=start, epochs=MAX_EPOCHS, verbose=2, callbacks=[
                      keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5,
                                                       patience=LR_PATIENCE, min_lr=1e-6),
                      keras.callbacks.ModelCheckpoint(directory / "epoch-{epoch:03d}.keras"),
                      EpochJournal(directory, history),
                      keras.callbacks.EarlyStopping(monitor="val_loss", mode="min",
                                                    patience=EARLY_PATIENCE, start_from_epoch=8),
                  ])
    write_json(directory / "fit_complete.json", {"epochs": len(history)}, immutable=True)
    return directory, history

def deployment_model(variant, model_path):
    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy("float32")
    saved = keras.models.load_model(model_path, compile=False, safe_mode=True)
    result = make_model(variant)
    result.set_weights(saved.get_weights())
    return result

def score_inputs(model, split):
    truth = np.array([class_to_index[row["class_id"]] for row in by_split[split]])
    probabilities = model.predict(make_dataset(split), verbose=0)
    if probabilities.shape != (len(truth), 38) or not np.isfinite(probabilities).all():
        raise ValueError(f"Invalid probabilities for {split}.")
    return truth, probabilities.argmax(axis=1)
'''

SELECT = '''# Checkpoint selection and candidate comparison only read validation labels.
selection_file = WORK / experiment_id / "heldout_selection.json"
if selection_file.exists():
    selection = json.loads(selection_file.read_bytes())
    if selection["run_id"] != run_id:
        raise RuntimeError("A candidate was already locked for held-out evaluation. Restore the original Phase 3 settings; do not tune after accessing the test set.")
else:
    validation_results = []
    for variant in CANDIDATES:
        directory, history = train_candidate(variant)
        epoch = best_epoch(history)
        model = deployment_model(variant, checkpoint(directory, epoch))
        truth, prediction = score_inputs(model, "validation")
        row = history[epoch - 1]
        validation_results.append({
            "variant": variant, "epoch": epoch, "val_loss": row["val_loss"],
            "accuracy": float(np.mean(truth == prediction)),
            "macro_f1": float(f1_score(truth, prediction, labels=range(38), average="macro", zero_division=0)),
            "checkpoint_sha256": file_sha256(checkpoint(directory, epoch)),
        })
        del model
        gc.collect()
    winner = max(validation_results, key=lambda row: (row["macro_f1"], -row["val_loss"]))
    selection = {"run_id": run_id, "winner": winner, "candidates": validation_results}
    write_json(selection_file, selection, immutable=True)

for candidate in selection["candidates"]:
    print(f"{candidate['variant']}: best-loss epoch {candidate['epoch']}; "
          f"validation accuracy {candidate['accuracy']:.2%}, macro F1 {candidate['macro_f1']:.2%}")
print("Frozen winner:", selection["winner"]["variant"])
'''

EVALUATE = '''winner = selection["winner"]
variant, epoch = winner["variant"], winner["epoch"]
directory = run / variant
selected_checkpoint = checkpoint(directory, epoch)
if file_sha256(selected_checkpoint) != winner["checkpoint_sha256"]:
    raise ValueError("The validation-selected checkpoint changed.")
history = json.loads((directory / "history.json").read_bytes())
export = run / "export"
export.mkdir(exist_ok=True)
model_file = export / "model.keras"
evaluation_file = run / "heldout_evaluation.json"
if evaluation_file.exists():
    evaluation = json.loads(evaluation_file.read_bytes())
else:
    model = deployment_model(variant, selected_checkpoint)
    model.save(model_file)
    truth, prediction = score_inputs(model, "test")
    labels = list(range(38))
    report = classification_report(truth, prediction, labels=labels, target_names=class_names,
                                   zero_division=0, output_dict=True)
    matrix = confusion_matrix(truth, prediction, labels=labels)
    first_image = str(color_root / by_split["test"][0]["path"])
    times = []
    for i in range(35):
        start = time.perf_counter()
        model(decode_leaf(first_image)[None, ...], training=False).numpy()
        if i >= 5:
            times.append((time.perf_counter() - start) * 1000)
    metrics = {
        "accuracy": float(np.mean(truth == prediction)), "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"], "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"], "test_samples": len(truth),
        "parameters": model.count_params(), "model_size_mb": model_file.stat().st_size / 1e6,
        "training_seconds": sum(row["seconds"] for row in history),
        "benchmark": {"device": device, "device_type": "GPU", "batch_size": 1,
                      "includes_image_preprocessing": True, "warmups": 5, "runs": 30,
                      "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))},
    }
    evaluation = {"metrics": metrics, "report": report, "matrix": matrix.tolist(), "model_sha256": file_sha256(model_file)}
    write_json(evaluation_file, evaluation, immutable=True)
if file_sha256(model_file) != evaluation["model_sha256"]:
    raise ValueError("Evaluated deployment weights have changed.")
metrics = evaluation["metrics"]

metadata = {**baseline_metadata,
    "architecture": "Optimized Custom CNN (four blocks)" if variant == "four_block_cnn" else "Optimized Custom CNN (extended baseline)",
    "model_variant": variant, "training_run_id": f"phase3-{run_id}", "trained_from_scratch": True,
    "baseline_reference": {"architecture": "Original Custom CNN", "accuracy": baseline_metrics["accuracy"],
                           "macro_f1": baseline_metrics["macro_f1"], "model_sha256": manifest["files"]["models/custom_cnn/model.keras"]},
    "validation_selection": selection, "phase3_training_config": RUN_CONFIG,
    "best_epoch": epoch, "epochs_completed": len(history), "final_batch_size": BATCH_SIZE,
    "runtime": {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": keras.__version__,
                "scikit_learn": sklearn.__version__, "device": device, "precision": FIT_POLICY},
}
for name, value in {
    "metadata": metadata, "metrics": metrics, "history": history,
    "classification_report": evaluation["report"],
    "confusion_matrix": {"class_names": class_names, "matrix": evaluation["matrix"]},
}.items():
    write_json(export / f"{name}.json", value)

archive = run / f"{experiment_id}-phase3-custom-cnn.zip"
entries = {
    name: export / PurePosixPath(name).name
    if name.startswith("models/custom_cnn/") and PurePosixPath(name).name != "class_names.json"
    else bundle / name
    for name in manifest["files"]
}
checksums = {name: file_sha256(path) for name, path in entries.items()}
if any(checksums[name] != manifest["files"][name] for name, path in entries.items() if path.is_relative_to(bundle)):
    raise ValueError("A preserved Phase 2 artifact changed.")
new_manifest = {**manifest, "files": checksums}
temporary = archive.with_suffix(".tmp")
with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
    for name, path in entries.items():
        zipped.write(path, name)
    zipped.writestr("manifest.json", json_bytes(new_manifest))
with zipfile.ZipFile(temporary) as zipped:
    if zipped.testzip() is not None:
        raise ValueError("Export failed CRC check.")
temporary.replace(archive)
print(f"Selected CNN on {metrics['test_samples']:,} held-out images: "
      f"accuracy {metrics['accuracy']:.2%}, macro F1 {metrics['macro_f1']:.2%}")
print(f"Original CNN: accuracy {baseline_metrics['accuracy']:.2%}, macro F1 {baseline_metrics['macro_f1']:.2%}")
print("Cumulative Windows import ZIP:", archive)
'''

PLOTS = '''fig, axes = plt.subplots(len(selection["candidates"]), 2,
                         figsize=(11, 3.4 * len(selection["candidates"])), squeeze=False,
                         layout="constrained")
for row, candidate in zip(axes, selection["candidates"]):
    name = candidate["variant"]
    entries = json.loads((run / name / "history.json").read_bytes())
    for ax, metric in zip(row, ("accuracy", "loss")):
        ax.plot([x["epoch"] for x in entries], [x[metric] for x in entries], label="Training")
        ax.plot([x["epoch"] for x in entries], [x[f"val_{metric}"] for x in entries], label="Validation")
        ax.axvline(candidate["epoch"], color="black", alpha=0.35, linestyle="--", label="Selected epoch")
        ax.set(title=f"{name} · {metric}", xlabel="Epoch")
        ax.legend()
fig.savefig(run / "training_curves.png", dpi=160)
plt.show()
print("Training curves saved to", run / "training_curves.png")
'''


def add_cell(cells, kind, text):
    cell = {"cell_type": kind, "source": text.splitlines(keepends=True),
            "metadata": {}, "id": f"phase3-{len(cells)}"}
    if kind == "code":
        compile(text, cell["id"], "exec")
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def build():
    artifacts = ROOT / "artifacts"
    pointer = json.loads((artifacts / "active.json").read_bytes())
    bundle = artifacts / "runs" / pointer["directory"]
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["experiment_id"] != "quick-57dd22e00b33561e":
        raise ValueError("Select the original Phase 2 experiment before building its seed.")
    baseline = bundle / "models" / "custom_cnn"
    metrics = json.loads((baseline / "metrics.json").read_bytes())
    if not 0.3890 < metrics["accuracy"] < 0.3892:
        raise ValueError("The active CNN is not the original Phase 2 baseline.")
    if not BASELINE_BACKUP.exists():
        with ZipFile(BASELINE_BACKUP, "x", ZIP_DEFLATED) as backup:
            for path in sorted(baseline.iterdir()):
                backup.write(path, f"custom_cnn/{path.name}")
            cpu = artifacts / "benchmarks" / manifest["experiment_id"] / "custom_cnn.json"
            backup.write(cpu, "custom_cnn/local_cpu_benchmark.json")
            backup.write(bundle / "dataset" / "split_manifest.json", "dataset/split_manifest.json")
    with ZipFile(BASELINE_BACKUP) as backup:
        for path in sorted(baseline.iterdir()):
            if backup.read(f"custom_cnn/{path.name}") != path.read_bytes():
                raise ValueError(f"Existing baseline backup differs for {path.name}.")

    seed = ROOT / ".cache" / "agrovision-phase3-seed.zip"
    seed.parent.mkdir(exist_ok=True)
    with ZipFile(seed, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for name, expected in manifest["files"].items():
            path = bundle / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Phase 2 artifact hash mismatch: {name}")
            archive.write(path, name)
        archive.write(manifest_path, "manifest.json")
    seed_hash = hashlib.sha256(seed.read_bytes()).hexdigest()
    phase2 = json.loads((ROOT / "training" / "agrovision_phase2_colab.ipynb").read_text(encoding="utf-8"))
    cells = []
    add_cell(cells, "markdown", "# AgroVision AI Phase 3\nCompare a longer scratch-trained baseline with a four-block scratch-trained CNN on the frozen Phase 2 split. Only the validation-selected winner is evaluated on test.")
    sections = [
        ("1. Configure the T4 runtime and mount Drive", SETUP),
        ("2. Verify the original experiment, split and class order",
         f"EXPECTED_SEED = {seed_hash!r}\nEXPECTED_SPLIT = {manifest['files']['dataset/split_manifest.json']!r}\n" + LOAD_SEED),
        ("3. Acquire original color images and verify all RGB hashes", IMAGES),
        ("4. Define the dataset pipeline and fit helpers", DATA_PIPELINE + "\n\n" + TRAIN),
        ("5. Train candidates and lock the winner on validation", SELECT),
        ("6. Evaluate the locked winner once and export", EVALUATE),
        ("7. Plot the measured training and validation curves", PLOTS),
    ]
    for title, code in sections:
        add_cell(cells, "markdown", f"## {title}")
        add_cell(cells, "code", code)
    path = ROOT / "training" / NOTEBOOK
    phase2["cells"] = cells
    path.write_text(json.dumps(phase2, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with ZipFile(DELIVERY / KIT, "w", ZIP_DEFLATED, compresslevel=1) as kit:
        kit.write(seed, "phase2_seed.zip", compress_type=0)
        kit.write(path, NOTEBOOK)
        kit.write(ROOT / "docs" / "PHASE3_COLAB.md", "PHASE3_COLAB.md")


if __name__ == "__main__":
    build()
