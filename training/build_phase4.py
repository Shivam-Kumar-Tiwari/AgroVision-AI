"""Seal Phase 4 helpers and the exact active QUICK reference into a Colab kit."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = "agrovision_phase4_full_colab.ipynb"
KIT = "AgroVision_AI_Phase4_Full_Colab.zip"
MODULES = ("phase4_data.py", "phase4_training.py", "phase4_research.py")

SETUP = '''# @title Phase 4 controls
KIT_PATH = "" # @param {type:"string"}
DATASET_ZIP = "" # @param {type:"string"}
DATASET_COLOR_ROOT = "" # @param {type:"string"}
TRAIN_CNN = True # @param {type:"boolean"}
TRAIN_MOBILENETV2 = False # @param {type:"boolean"}
TRAIN_RESNET50 = False # @param {type:"boolean"}
ALLOW_CPU_TRAINING = False # @param {type:"boolean"}
BATCH_SIZE = 32 # @param {type:"integer"}
CNN_EPOCHS = 50 # @param {type:"integer"}
HEAD_EPOCHS = 15 # @param {type:"integer"}
FINE_EPOCHS = 15 # @param {type:"integer"}
FINE_TUNE = True # @param {type:"boolean"}
CLASS_BALANCE = "none" # @param ["none", "sqrt"]

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from zipfile import ZipFile

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from google.colab import drive

if keras.__version__ != "3.13.2":
    raise RuntimeError("The Windows app uses Keras 3.13.2. Run %pip install keras==3.13.2 in a new cell, restart the runtime, then rerun this section.")
if BATCH_SIZE not in (32, 16, 8) or not (1 <= CNN_EPOCHS <= 50 and 1 <= HEAD_EPOCHS <= 15 and 1 <= FINE_EPOCHS <= 15):
    raise ValueError("Use batch 32/16/8, CNN epochs 1–50 and head/fine epochs 1–15.")
if CLASS_BALANCE not in {"none", "sqrt"}:
    raise ValueError("Choose none or sqrt class weights.")
gpus = tf.config.list_physical_devices("GPU")
if not gpus and not ALLOW_CPU_TRAINING:
    raise RuntimeError("No TensorFlow GPU detected. Select Runtime → Change runtime type → T4 GPU. CPU training requires explicit opt-in.")
details = tf.config.experimental.get_device_details(gpus[0]) if gpus else {}
for device in gpus:
    if not tf.config.experimental.get_memory_growth(device):
        tf.config.experimental.set_memory_growth(device, True)
gpu_name = details.get("device_name", "GPU") if gpus else "CPU"
fit_policy = "mixed_float16" if tuple(details.get("compute_capability", (0, 0))) >= (7, 0) else "float32"
if gpus and shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"], check=False)
SCRATCH = Path("/content/agrovision-phase4")
SCRATCH.mkdir(exist_ok=True)
free_gib = shutil.disk_usage(SCRATCH).free / 2**30
print(f"TensorFlow {tf.__version__} · Keras {keras.__version__} · {gpu_name} · {fit_policy} · {free_gib:.1f} GiB local disk free")
if free_gib < 8:
    print("Low local disk space. Free space before downloading or extracting the full archive.")
CONFIG = {"batch_size": BATCH_SIZE, "cnn_epochs": CNN_EPOCHS, "head_epochs": HEAD_EPOCHS,
          "fine_epochs": FINE_EPOCHS, "fine_tune": FINE_TUNE, "class_balance": CLASS_BALANCE, "fit_policy": fit_policy}
'''

PERSIST = '''drive.mount("/content/drive")
WORK = Path("/content/drive/MyDrive/AgroVision/Phase4-FULL")
WORK.mkdir(parents=True, exist_ok=True)
probe = WORK / f".drive-probe-{uuid.uuid4().hex}"
probe.write_text("verified", encoding="utf-8")
if probe.read_text(encoding="utf-8") != "verified":
    raise OSError("Google Drive did not round-trip the storage check.")
probe.unlink()
print("Persistent work directory:", WORK)

kit_name = "AgroVision_AI_Phase4_Full_Colab.zip"
locations = [
    Path("/content") / kit_name, Path("/") / kit_name, Path.cwd() / kit_name,
    Path("/content/drive/MyDrive") / kit_name, Path("/content/drive/MyDrive/AgroVision") / kit_name,
]
kit = Path(KIT_PATH).expanduser() if KIT_PATH else next((p for p in locations if p.is_file()), None)
if kit is None or not kit.is_file():
    raise FileNotFoundError(f"Upload {kit_name} to Colab Files, or store it on Drive and set KIT_PATH to its full Colab path. Re-upload after VM loss if needed.")

def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

support = SCRATCH / "support"
support.mkdir(exist_ok=True)
with ZipFile(kit) as archive:
    for name, expected in KIT_HASHES.items():
        target = support / name
        if target.is_file() and sha(target) == expected:
            continue
        pending = target.with_suffix(".pending")
        with archive.open(name) as source, pending.open("wb") as out:
            shutil.copyfileobj(source, out)
        if sha(pending) != expected:
            raise ValueError(f"Incorrect or damaged Phase 4 kit member: {name}")
        pending.replace(target)

sys.path.insert(0, str(support))
from phase4_data import acquire_dataset, build_full_dataset, file_sha256, read_json, verify_splits, write_json
from phase4_training import MODEL_NAMES, make_dataset, resource_usage, train_and_lock
from phase4_research import evaluate_locked, export_bundle

QUICK = SCRATCH / "quick-reference"
with ZipFile(support / "quick_reference.zip") as archive:
    quick_manifest = json.loads(archive.read("manifest.json"))
    for name, expected in quick_manifest["files"].items():
        target = QUICK / name
        if not target.resolve().is_relative_to(QUICK.resolve()):
            raise ValueError(f"Invalid QUICK reference path: {name}")
        if target.is_file() and sha(target) == expected:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(".pending")
        with archive.open(name) as source, pending.open("wb") as out:
            shutil.copyfileobj(source, out)
        if sha(pending) != expected:
            raise ValueError(f"QUICK reference checksum mismatch: {name}")
        pending.replace(target)

classes = read_json(QUICK / "models/custom_cnn/class_names.json")
existing = sorted(WORK.glob("full-*/training/*/*/*/history.json"))
print("Existing Drive epoch journals:", len(existing))
for entry in existing[-10:]:
    print(entry.relative_to(WORK))
'''

ACQUIRE = '''if not DATASET_ZIP and not DATASET_COLOR_ROOT and importlib.util.find_spec("kagglehub") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
if not DATASET_ZIP and not DATASET_COLOR_ROOT:
    from google.colab import userdata
    try:
        secret = userdata.get("KAGGLE_API_TOKEN")
        if secret:
            os.environ["KAGGLE_API_TOKEN"] = secret
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        pass
    finally:
        if "secret" in globals():
            del secret
color_root, provenance = acquire_dataset(SCRATCH, classes, archive=DATASET_ZIP, color_root=DATASET_COLOR_ROOT)
if color_root.is_relative_to(Path("/content/drive")):
    raise ValueError("Images must be read from Colab local storage. Set DATASET_ZIP to the Drive ZIP so this cell extracts its color images locally.")
print("Original color images:", color_root, "| source:", provenance)
'''

SUMMARY = '''def completed_metrics():
    result = {}
    for name in MODEL_NAMES:
        path = experiment / "bundle" / "models" / name / "metrics.json"
        if path.is_file():
            result[name] = read_json(path)
    return result

for name, item in completed_metrics().items():
    fields = item["research"]
    quick, full, paired = fields["quick_shared_test"], fields["shared_test"], fields["paired_shared_test"]
    ci = paired["accuracy_delta_ci"]
    print(f"{name} · shared test n={full['test_samples']:,}")
    print(f"  QUICK: accuracy {quick['accuracy']:.2%}, macro F1 {quick['macro_f1']:.2%}")
    print(f"  FULL:  accuracy {full['accuracy']:.2%}, macro F1 {full['macro_f1']:.2%}")
    print(f"  Paired accuracy delta {100 * paired['accuracy_delta']:+.2f} pp", ci)
if not completed_metrics():
    print("No evaluated FULL model is available yet.")
print("Shared-test results are exploratory because QUICK test results informed earlier work.")
'''

FULL_SUMMARY = '''for name, item in completed_metrics().items():
    independent = item["research"]["independent_test"]
    print(f"{name} · FULL test n={item['test_samples']:,} · accuracy {item['accuracy']:.2%} · macro F1 {item['macro_f1']:.2%}",
          "| group-bootstrap accuracy CI:", item["accuracy_ci"])
    if independent["test_samples"]:
        print(f"  Novel documented leaf groups: n={independent['test_samples']:,}, "
              f"{len(independent['class_indices_scored'])} supported classes, "
              f"accuracy {independent['accuracy']:.2%}, macro F1 {independent['macro_f1']:.2%}")
    else:
        print("  Independent documented-leaf subset unavailable.")
    print("  Runtime measurement:", item["benchmark"])
if not completed_metrics():
    print("No evaluated FULL model is available yet.")
'''

PLOTS = '''plots = experiment / "plots"
plots.mkdir(exist_ok=True)
for name, metrics in completed_metrics().items():
    model = experiment / "bundle" / "models" / name
    history = read_json(model / "history.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    for ax, key in zip(axes, ["accuracy", "loss"]):
        for series in (key, f"val_{key}"):
            ax.plot([r["epoch"] for r in history], [r[series] for r in history], label=series)
        ax.set(title=f"{name} {key}", xlabel="Cumulative epoch")
        ax.legend()
    fig.savefig(plots / f"{name}-curves.png", dpi=150)
    plt.show()
    matrix = np.asarray(read_json(model / "confusion_matrix.json")["matrix"])
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    im = ax.imshow(matrix, cmap="Greens")
    fig.colorbar(im, ax=ax, label="Test images")
    ax.set(title=f"{name} FULL confusion matrix", xlabel="Predicted class index", ylabel="True class index")
    fig.savefig(plots / f"{name}-full-confusion.png", dpi=150)
    plt.show()
    wrong = np.where(np.eye(len(matrix), dtype=bool), 0, matrix)
    pairs = np.unravel_index(np.argsort(wrong, axis=None)[-5:][::-1], wrong.shape)
    print("Top confusions:", [(classes[i], classes[j], int(wrong[i, j])) for i, j in zip(*pairs) if wrong[i, j]])
    report = read_json(model / "classification_report.json")
    print("Lowest class F1:", sorted(((c, report[c]["f1-score"], report[c]["support"]) for c in classes), key=lambda x: x[1])[:5])
'''


def train_cell(model, flag):
    return f'''if {flag}:
    train_and_lock("{model}", experiment, SCRATCH, color_root, rows, dataset_metadata, CONFIG)
else:
    print("{model} training disabled in section 1.")
'''


def eval_cell(model, flag):
    return f'''if {flag}:
    evaluate_locked("{model}", experiment, SCRATCH, color_root, rows, dataset_metadata, QUICK, gpu_name, bool(gpus))
    export_bundle(experiment, ["{model}"])
else:
    print("{model} evaluation disabled in section 1.")
'''


def notebook_cells(hashes):
    return [
        ("Environment and GPU setup", SETUP),
        ("Persistent Drive, companion archive and QUICK reference", f"KIT_HASHES = {hashes!r}\n" + PERSIST),
        ("Dataset acquisition", ACQUIRE),
        ("Validate images and group physical leaves", '''
experiment, rows, dataset_metadata = build_full_dataset(color_root, QUICK, support / "official_leaf_map.json", provenance, WORK)
print("Exclusions:", {k: dataset_metadata[k] for k in ("invalid_images", "exact_duplicates_removed", "conflicting_group_images_removed")})
'''),
        ("Verify and freeze the FULL partitions", '''
quick_rows = read_json(QUICK / "dataset/split_manifest.json")
verify_splits(rows, quick_rows, classes)
assert file_sha256(experiment / "bundle/dataset/split_manifest.json") == dataset_metadata["split_sha256"]
print(dataset_metadata["experiment_id"], dataset_metadata["split_counts"], dataset_metadata["test_subsets"])
print("Independent documented leaf classes:", len(dataset_metadata["independent_test_classes"]))
'''),
        ("Dataset visualization", '''
counts = read_json(experiment / "bundle/dataset/class_distribution.json")
fig, ax = plt.subplots(figsize=(12, 3), layout="constrained")
bottom = np.zeros(len(counts))
for name in ("train", "validation", "test"):
    values = np.asarray([row[name] for row in counts])
    ax.bar(range(len(counts)), values, bottom=bottom, label=name)
    bottom += values
ax.set(xlabel="Frozen class index", ylabel="Eligible images")
ax.legend()
plt.show()
'''),
        ("Prepare and check the tf.data pipeline", '''
training_rows = [row for row in rows if row["split"] == "train"]
images, labels = next(iter(make_dataset(color_root, training_rows, classes, BATCH_SIZE, shuffle_seed=42)))
assert images.shape[1:] == (224, 224, 3) and images.dtype == tf.float32
counts = read_json(experiment / "bundle/dataset/class_distribution.json")
print("Batch shape:", images.shape, "| per-class training counts:",
      min(row["train"] for row in counts), "to", max(row["train"] for row in counts), "|", resource_usage())
'''),
        ("Optimized Custom CNN training", train_cell("custom_cnn", "TRAIN_CNN")),
        ("CNN held-out evaluation and immediate export", eval_cell("custom_cnn", "TRAIN_CNN")),
        ("MobileNetV2 head and upper-block fine-tuning", train_cell("mobilenetv2", "TRAIN_MOBILENETV2")),
        ("MobileNetV2 held-out evaluation and immediate export", eval_cell("mobilenetv2", "TRAIN_MOBILENETV2")),
        ("ResNet50 head and upper-block fine-tuning", train_cell("resnet50", "TRAIN_RESNET50")),
        ("ResNet50 held-out evaluation and immediate export", eval_cell("resnet50", "TRAIN_RESNET50")),
        ("Shared-test paired QUICK versus FULL comparison", SUMMARY),
        ("FULL-test and independent documented-group summary", FULL_SUMMARY),
        ("Learning curves, confusion matrices and errors", PLOTS),
        ("Final cumulative artifact export", '''
if completed_metrics():
    final = export_bundle(experiment)
    print("Download from Google Drive:", final)
else:
    print("Train and evaluate at least one model before exporting.")
'''),
    ]


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build():
    artifacts = ROOT / "artifacts"
    index = artifacts / "experiments.json"
    registered = json.loads(index.read_bytes()) if index.is_file() else {}
    pointer = registered.get("quick-57dd22e00b33561e") or json.loads((artifacts / "active.json").read_bytes())["directory"]
    quick = artifacts / "runs" / pointer
    manifest = json.loads((quick / "manifest.json").read_bytes())
    if manifest["experiment_id"] != "quick-57dd22e00b33561e":
        raise ValueError("Build the kit from the preserved QUICK snapshot.")
    seed = ROOT / ".cache" / "phase4-quick-reference.zip"
    with ZipFile(seed, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for name, expected in sorted(manifest["files"].items()):
            source = quick / name
            if checksum(source) != expected:
                raise ValueError(f"Damaged QUICK artifact: {name}")
            archive.write(source, name)
        archive.write(quick / "manifest.json", "manifest.json")
    leaf_map = ROOT / ".cache" / "agrovision-data" / "official-leaf-map.json"
    assets = {name: ROOT / "training" / "phase4" / name for name in MODULES}
    assets.update({"official_leaf_map.json": leaf_map, "quick_reference.zip": seed})
    hashes = {name: checksum(path) for name, path in assets.items()}
    cells = [{"cell_type": "markdown", "metadata": {}, "id": "phase4-cover",
              "source": ["# AgroVision AI Phase 4\n", "\n",
                         "FULL PlantVillage research. Run sections 1–7, then the enabled training/evaluation pairs. ",
                         "Keep the companion ZIP and committed checkpoints on Drive for recovery.\n"]}]
    for i, (title, source) in enumerate(notebook_cells(hashes), 1):
        compile(source, f"phase4-cell-{i}", "exec")
        cells.append({"cell_type": "markdown", "metadata": {}, "id": f"phase4-title-{i}", "source": [f"## {i}. {title}\n"]})
        cells.append({"cell_type": "code", "metadata": {}, "id": f"phase4-code-{i}", "execution_count": None,
                      "outputs": [], "source": source.splitlines(keepends=True)})
    notebook = ROOT / "training" / NOTEBOOK
    notebook.write_text(json.dumps({
        "nbformat": 4, "nbformat_minor": 5, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": cells,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with ZipFile(ROOT / "deliverables" / KIT, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in assets.items():
            archive.write(path, name, compress_type=ZIP_STORED if path.suffix == ".zip" else ZIP_DEFLATED)
        archive.write(notebook, NOTEBOOK)
        archive.write(ROOT / "docs" / "PHASE4_RESEARCH.md", "PHASE4_RESEARCH.md")


if __name__ == "__main__":
    build()
