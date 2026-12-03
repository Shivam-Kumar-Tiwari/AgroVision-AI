import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from .config import ARTIFACTS, MODEL_NAMES
from .services.artifacts import (
    EXPERIMENT, MODEL_FILES, REQUIRED_DATASET_FILES, ArtifactError, experiment_bundles, model_metadata, read_json,
)
from .services.inference import Models, decode_leaf

MAX_UNPACKED = 1024**3


def check_path(name):
    parts = PurePosixPath(name).parts
    if (not parts or name != "/".join(parts) or any(not part or part in {".", "..", "/"}
            or any(char in part for char in "\\:") for part in parts)):
        raise ArtifactError(f"Invalid bundle path: {name!r}")
    if parts[0] == "dataset":
        if len(parts) == 2 and parts[1] in REQUIRED_DATASET_FILES:
            return
        if len(parts) == 3 and parts[1] == "samples" and Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}:
            return
    if len(parts) == 3 and parts[0] == "models" and parts[1] in MODEL_NAMES and parts[2] in MODEL_FILES:
        return
    raise ArtifactError(f"Unexpected file in bundle: {name!r}")


@contextmanager
def lock_references(artifact_root):
    """Serialize local imports and default selection across command processes."""
    with (artifact_root / ".references.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def write_reference(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as pointer:
        json.dump(data, pointer)
        pointer.write("\n")
    pointer_path = Path(pointer.name)
    try:
        pointer_path.replace(path)
    finally:
        pointer_path.unlink(missing_ok=True)


def write_active_reference(artifact_root, directory):
    write_reference(artifact_root / "active.json", {"directory": directory})


def set_default_experiment(experiment_id, artifact_root=ARTIFACTS):
    if not artifact_root.is_dir():
        raise ArtifactError(f"Experiment {experiment_id} is not installed.")
    with lock_references(artifact_root):
        _, installed = experiment_bundles(artifact_root)
        if experiment_id not in installed:
            raise ArtifactError(f"Experiment {experiment_id} is not installed.")
        path, _ = installed[experiment_id]
        if not all(model_metadata(path, model) is not None for model in MODEL_NAMES):
            raise ArtifactError("A three-model snapshot is required for a default experiment switch.")
        write_active_reference(artifact_root, path.name)


def import_bundle(archive, artifact_root=ARTIFACTS, verify_model=True, *, activate=True):
    runs = artifact_root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".import-", dir=runs) as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        with zipfile.ZipFile(archive) as z:
            entries = [entry for entry in z.infolist() if not entry.is_dir()]
            if sum(entry.file_size for entry in entries) > MAX_UNPACKED:
                raise ArtifactError("Bundle exceeds the 1 GB extraction limit.")
            names = {entry.filename for entry in entries}
            if len(names) != len(entries) or "manifest.json" not in names:
                raise ArtifactError("Bundle has duplicate files or no manifest.")
            manifest_payload = z.read("manifest.json")
            (staged / "manifest.json").write_bytes(manifest_payload)
            manifest = read_json(staged / "manifest.json")
            files = manifest.get("files", {})
            experiment_id = manifest.get("experiment_id", "")
            if (not isinstance(experiment_id, str) or not EXPERIMENT.fullmatch(experiment_id)
                    or manifest.get("schema_version") != 1 or set(files) != names - {"manifest.json"}):
                raise ArtifactError("Bundle manifest does not match the archive.")
            for path, checksum in files.items():
                check_path(path)
                target = staged / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(path) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                with target.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
                        raise ArtifactError(f"Checksum mismatch for {path}.")

        dataset = read_json(staged / "dataset" / "dataset_metadata.json")
        split_hash = files.get("dataset/split_manifest.json")
        if (dataset.get("experiment_id") != experiment_id or split_hash != dataset.get("split_sha256")
                or not all((staged / "dataset" / name).is_file() for name in REQUIRED_DATASET_FILES)):
            raise ArtifactError("Dataset metadata does not match the manifest.")
        samples = read_json(staged / "dataset" / "samples.json")
        if not samples or any(f"dataset/samples/{sample['filename']}" not in files for sample in samples):
            raise ArtifactError("The held-out sample files are missing or incomplete.")
        model_ids = [model_id for model_id in MODEL_NAMES if model_metadata(staged, model_id) is not None]
        if not model_ids:
            raise ArtifactError("No compatible evaluated model was included.")
        if verify_model:
            registry = Models()
            image = decode_leaf((staged / "dataset" / "samples" / samples[0]["filename"]).read_bytes())
            for model_id in model_ids:
                registry.predict(staged, model_id, image)

        directory = f"{experiment_id[:46]}-{hashlib.sha256(manifest_payload).hexdigest()[:12]}"
        destination = runs / directory
        with lock_references(artifact_root):
            if not destination.exists():
                staged.rename(destination)
            if activate:
                # Retain the older active-only layout when creating its first registry.
                _, installed = experiment_bundles(artifact_root)
                registry = {name: path.name for name, (path, _) in installed.items() if path.parent == runs}
                registry[experiment_id] = directory
                write_reference(artifact_root / "experiments.json", registry)
                write_active_reference(artifact_root, directory)
    return experiment_id, model_ids


def main():
    parser = argparse.ArgumentParser(description="Verify and import a trusted AgroVision training ZIP.")
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--select", metavar="EXPERIMENT", help="Switch the default to an installed three-model experiment.")
    args = parser.parse_args()
    if bool(args.archive) == bool(args.select):
        parser.error("Provide an archive or use --select EXPERIMENT.")
    try:
        if args.select:
            set_default_experiment(args.select)
            print(f"Default experiment {args.select}")
            return
        experiment_id, models = import_bundle(args.archive)
    except (ValueError, OSError, zipfile.BadZipFile, KeyError, AttributeError) as exc:
        parser.exit(1, f"Import failed: {exc}\n")
    print(f"Active experiment {experiment_id}: {', '.join(models)}")


if __name__ == "__main__":
    main()
