import json
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

from ..config import INPUT_SPEC, MODEL_NAMES, ROOT

EXPERIMENT = re.compile(r"^[a-z0-9-]{1,64}$")
MODEL_FILES = {"model.keras", "metadata.json", "class_names.json", "metrics.json",
               "history.json", "confusion_matrix.json", "classification_report.json"}
REQUIRED_DATASET_FILES = {"dataset_metadata.json", "split_manifest.json", "class_distribution.json",
                          "training_config.json", "samples.json"}
BASELINE_BACKUP = ROOT / "backups" / "AgroVision_Phase2_CustomCNN_Baseline.zip"
BASELINE_ID = "custom_cnn_baseline"


def model_display_name(model_id, metadata):
    if model_id == "custom_cnn" and metadata.get("model_variant"):
        return "Optimized Custom CNN"
    return MODEL_NAMES[model_id]


def cpu_benchmark_path(artifact_root, metadata, protocol=None):
    folder = artifact_root / "benchmarks"
    if protocol:
        folder /= protocol
    folder /= metadata["experiment_id"]
    run_id = metadata.get("training_run_id")
    if isinstance(run_id, str) and EXPERIMENT.fullmatch(run_id):
        folder /= run_id
    return folder / f"{metadata['model_id']}.json"


def original_cnn_metrics(bundle, optimized_metadata):
    reference = optimized_metadata.get("baseline_reference", {})
    if not reference or not BASELINE_BACKUP.is_file():
        return None
    with ZipFile(BASELINE_BACKUP) as backup:
        def record(filename):
            return json.loads(backup.read(f"custom_cnn/{filename}.json"))

        if hashlib.sha256(backup.read("custom_cnn/model.keras")).hexdigest() != reference.get("model_sha256"):
            raise ValueError("The archived CNN does not match the optimized model's baseline reference.")
        metadata = record("metadata")
        if (metadata["split_sha256"] != optimized_metadata["split_sha256"]
                or record("class_names") != read_json(bundle / "models" / "custom_cnn" / "class_names.json")):
            raise ValueError("The archived CNN has a different frozen dataset or class mapping.")
        return {
            "model_id": BASELINE_ID, "name": "Original Custom CNN", "research_only": True,
            "metadata": metadata, "metrics": record("metrics"), "history": record("history"),
            "confusion_matrix": record("confusion_matrix"), "classification_report": record("classification_report"),
            "cpu_benchmark": record("local_cpu_benchmark"),
        }


class ArtifactError(ValueError):
    pass


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def optional_json(path: Path, default=None):
    return read_json(path) if path.is_file() else default


def active_bundle(root: Path) -> Path:
    active = optional_json(root / "active.json")
    if active is None:
        return root
    directory = active.get("directory", "")
    if not isinstance(directory, str) or not EXPERIMENT.fullmatch(directory):
        raise ArtifactError("Invalid active artifact reference.")
    return root / "runs" / directory


def experiment_bundles(root: Path):
    """Return the default bundle and the explicitly installed experiment snapshots."""
    installed = {}
    registry = optional_json(root / "experiments.json", {})
    if not isinstance(registry, dict):
        raise ArtifactError("Invalid installed experiment registry.")
    for experiment_id, directory in registry.items():
        if not (EXPERIMENT.fullmatch(experiment_id) and isinstance(directory, str) and EXPERIMENT.fullmatch(directory)):
            raise ArtifactError("Invalid installed experiment reference.")
        path = root / "runs" / directory
        try:
            metadata = optional_json(path / "dataset" / "dataset_metadata.json", {})
            if metadata.get("experiment_id") == experiment_id:
                installed[experiment_id] = (path, metadata)
        except (ValueError, AttributeError, OSError):
            continue
    try:
        default = active_bundle(root)
        metadata = optional_json(default / "dataset" / "dataset_metadata.json", {})
        if isinstance(metadata.get("experiment_id"), str):
            installed[metadata["experiment_id"]] = (default, metadata)
            return default, installed
    except (ValueError, AttributeError, OSError):
        if not installed:
            raise
    if installed:
        fallback = next((item for item in installed.values() if item[1].get("mode", "").upper() == "QUICK"),
                        next(iter(installed.values())))
        return fallback[0], installed
    return default, installed


def model_metadata(bundle: Path, model_id: str):
    if model_id not in MODEL_NAMES:
        raise ArtifactError("Unknown model identifier.")
    folder = bundle / "models" / model_id
    if not folder.is_dir():
        return None
    if not all((folder / name).is_file() for name in MODEL_FILES):
        raise ArtifactError("The model bundle is incomplete.")
    metadata = read_json(folder / "metadata.json")
    classes = read_json(folder / "class_names.json")
    dataset = read_json(bundle / "dataset" / "dataset_metadata.json")
    if (metadata.get("schema_version") != 1 or metadata.get("model_id") != model_id
            or not EXPERIMENT.fullmatch(str(metadata.get("experiment_id", "")))
            or metadata.get("input") != INPUT_SPEC or metadata.get("deployment_precision") != "float32"
            or metadata.get("training_status") != "trained" or metadata.get("evaluation_status") != "evaluated"
            or metadata.get("experiment_id") != dataset.get("experiment_id")
            or metadata.get("split_sha256") != dataset.get("split_sha256")):
        raise ArtifactError("Model metadata is incompatible with this runtime or experiment.")
    if (not isinstance(classes, list) or len(classes) != metadata.get("class_count")
            or len(classes) != 38 or not all(isinstance(c, str) and c.count("___") == 1 for c in classes)
            or len(set(classes)) != len(classes) or len({c.split("___", 1)[0] for c in classes}) != 14
            or dataset.get("class_names") != classes):
        raise ArtifactError("Class order is invalid or differs from the dataset.")
    return metadata, classes
