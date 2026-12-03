import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import ARTIFACTS, DATA, INPUT_SPEC, MAX_UPLOAD_BYTES, MODEL_NAMES
from backend.app.import_bundle import check_path, import_bundle, set_default_experiment, write_active_reference
from backend.app.main import create_app
from backend.app.services.artifacts import BASELINE_BACKUP, ArtifactError, active_bundle
from backend.app.services.inference import decode_leaf


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path))


def image_bytes(fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (121, 87), (22, 93, 173)).save(buf, format=fmt)
    return buf.getvalue()


def test_health_model_discovery_and_metrics(client):
    assert client.get("/api/health").json() == {"status": "ok", "experiment_id": None, "installed_models": 0}
    models = client.get("/api/models?verify=true").json()
    assert [entry["id"] for entry in models] == list(MODEL_NAMES)
    assert all(entry["status"] == "missing" for entry in models)
    assert client.get("/api/metrics").json() == []
    assert client.get("/api/metrics/mobilenetv2").status_code == 404
    assert client.get("/api/dataset").json()["benchmark"]["classes"] == 38
    assert len(client.get("/api/diseases").json()) == 38


def test_missing_model_and_unknown_model(client):
    files = {"file": ("leaf.png", image_bytes(), "image/png")}
    assert client.post("/api/predict", files=files).status_code == 503
    assert client.post("/api/predict", data={"model_id": "unknown"}, files=files).status_code == 404


@pytest.mark.parametrize("payload", [b"no image", image_bytes("GIF"), image_bytes()[:50]])
def test_invalid_and_corrupt_images(client, payload):
    assert client.post("/api/predict", files={"file": ("x.png", payload)}).status_code == 422


def test_maximum_upload(client):
    payload = b"0" * (MAX_UPLOAD_BYTES + 1)
    assert client.post("/api/predict", files={"file": ("x.png", payload)}).status_code == 413


def test_pixels_match_notebook_contract():
    raw = image_bytes()
    image = decode_leaf(raw)
    assert image.shape == (224, 224, 3)
    assert image.dtype == np.float32
    np.testing.assert_array_equal(image[0, 0], [22, 93, 173])


@pytest.mark.parametrize("name", ["dataset/../manifest.json", "/dataset/abc.json", "models/pass/model.keras", "dataset\\x.json"])
def test_disallow_paths_outside_bundle_contract(name):
    with pytest.raises(ArtifactError):
        check_path(name)


def test_invalid_import_keeps_previous_pointer(tmp_path):
    pointer = tmp_path / "active.json"
    pointer.write_text('{"directory":"previous"}')
    bundle = tmp_path / "invalid.zip"
    with zipfile.ZipFile(bundle, "w") as z:
        z.writestr("manifest.json", json.dumps({"schema_version": 1, "experiment_id": "quick-test", "files": {}}))
        z.writestr("unexpected.txt", "X")
    with pytest.raises(ArtifactError, match="manifest"):
        import_bundle(bundle, tmp_path)
    assert json.loads(pointer.read_text())["directory"] == "previous"


def test_bad_bundle_checksum_is_rejected(tmp_path):
    archive = tmp_path / "bad-checksum.zip"
    member = "dataset/dataset_metadata.json"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("manifest.json", json.dumps({"schema_version": 1, "experiment_id": "full-test", "files": {member: "0" * 64}}))
        z.writestr(member, "{}")
    with pytest.raises(ArtifactError, match="Checksum mismatch"):
        import_bundle(archive, tmp_path)
    assert not (tmp_path / "active.json").exists()


@pytest.mark.parametrize("legacy_active_only", [False, True])
def test_import_registers_both_experiments(tmp_path, legacy_active_only):
    classes = [item["class_id"] for item in json.loads((DATA / "diseases.json").read_bytes())]
    artifact_root = tmp_path / "artifacts"
    for mode in ("quick", "full"):
        experiment_id = f"{mode}-test"
        manifest = {"schema_version": 1, "experiment_id": experiment_id, "files": {}}
        split = json.dumps([experiment_id]).encode()
        split_sha = hashlib.sha256(split).hexdigest()
        dataset = {"experiment_id": experiment_id, "mode": mode.upper(), "class_names": classes,
                   "split_sha256": split_sha}
        files = {"dataset/dataset_metadata.json": json.dumps(dataset).encode(),
                 "dataset/split_manifest.json": split,
                 "dataset/samples.json": b'[{"filename":"leaf.png"}]',
                 "dataset/samples/leaf.png": image_bytes(),
                 "dataset/class_distribution.json": b"[]",
                 "dataset/training_config.json": b"{}"}
        for model_id in MODEL_NAMES:
            folder = f"models/{model_id}/"
            metadata = {"schema_version": 1, "experiment_id": experiment_id, "model_id": model_id,
                        "split_sha256": split_sha, "class_count": len(classes),
                        "input": INPUT_SPEC, "deployment_precision": "float32",
                        "training_status": "trained", "evaluation_status": "evaluated"}
            files[folder + "metadata.json"] = json.dumps(metadata).encode()
            files[folder + "class_names.json"] = json.dumps(classes).encode()
            for name in ("model.keras", "metrics.json", "history.json", "confusion_matrix.json",
                         "classification_report.json"):
                files[folder + name] = b"{}"
        archive = tmp_path / f"{mode}.zip"
        with zipfile.ZipFile(archive, "w") as package:
            for name, payload in files.items():
                package.writestr(name, payload)
                manifest["files"][name] = hashlib.sha256(payload).hexdigest()
            package.writestr("manifest.json", json.dumps(manifest))
        assert import_bundle(archive, artifact_root, verify_model=False) == (experiment_id, list(MODEL_NAMES))
        if mode == "quick" and legacy_active_only:
            (artifact_root / "experiments.json").unlink()

    client = TestClient(create_app(artifact_root))
    inventory = client.get("/api/experiments").json()
    assert inventory["default_id"] == "full-test"
    assert {item["id"] for item in inventory["experiments"]} == {"quick-test", "full-test"}
    set_default_experiment("quick-test", artifact_root)
    assert client.get("/api/experiments").json()["default_id"] == "quick-test"


def test_experiment_routing_and_quick_fallback(tmp_path):
    registry = {"quick-test": "quick-snapshot", "full-test": "full-snapshot"}
    for experiment_id, folder in registry.items():
        dataset = tmp_path / "runs" / folder / "dataset"
        dataset.mkdir(parents=True)
        (dataset / "dataset_metadata.json").write_text(json.dumps({
            "experiment_id": experiment_id, "mode": experiment_id.split("-")[0].upper(),
        }))
    (tmp_path / "experiments.json").write_text(json.dumps(registry))
    write_active_reference(tmp_path, "full-snapshot")
    client = TestClient(create_app(tmp_path))
    inventory = client.get("/api/experiments").json()
    assert inventory["default_id"] == "full-test"
    assert [item["mode"] for item in inventory["experiments"]] == ["QUICK", "FULL"]
    assert client.get("/api/dataset").json()["experiment"]["experiment_id"] == "full-test"
    assert client.get("/api/dataset?experiment_id=quick-test").json()["experiment"]["experiment_id"] == "quick-test"
    assert client.get("/api/samples/leaf.jpg?experiment_id=unknown").status_code == 404
    assert client.post("/api/predict", data={"experiment_id": "../bad"},
                       files={"file": ("leaf.png", image_bytes())}).status_code == 404
    write_active_reference(tmp_path, "missing-snapshot")
    assert client.get("/api/experiments").json()["default_id"] == "quick-test"
    assert client.get("/api/health").json()["experiment_id"] == "quick-test"


def test_real_bundle_prediction():
    installed = active_bundle(ARTIFACTS)
    if not (installed / "models" / "mobilenetv2" / "model.keras").is_file():
        pytest.skip("No evaluated MobileNetV2 artifact imported.")
    client = TestClient(create_app())
    inventory = client.get("/api/experiments").json()["experiments"]
    for trial in inventory:
        verify_experiment_predictions(client, trial["id"])


def verify_experiment_predictions(client, experiment_id):
    query = {"experiment_id": experiment_id}
    source = client.get("/api/dataset", params=query).json()
    samples = source["samples"]
    classes = source["experiment"]["class_names"]
    assert len(samples) == len(classes) == 38
    discovered = client.get("/api/models", params=query).json()
    for model in (item for item in discovered if item["status"] in {"installed", "ready"}):
        for sample in samples[::9]:
            image = client.get(f"/api/samples/{sample['filename']}", params=query)
            assert image.status_code == 200
            response = client.post("/api/predict", data={"model_id": model["id"], **query},
                                   files={"file": (sample["filename"], image.content)})
            assert response.status_code == 200, response.text
            result = response.json()
            top = result["top_predictions"]
            assert result["model_id"] == model["id"]
            assert result["prediction"] == top[0]
            assert result["experiment_id"] == source["experiment"]["experiment_id"]
            assert result["inference_ms"] > 0
            assert len(top) == 3 and sum(row["confidence"] for row in top) <= 1.000001
            assert all(row["class_id"] in classes and 0 <= row["confidence"] <= 1 for row in top)
            assert top == sorted(top, key=lambda row: row["confidence"], reverse=True)
        metrics = client.get(f"/api/metrics/{model['id']}", params=query).json()
        assert metrics["metadata"]["split_sha256"] == source["experiment"]["split_sha256"]
        assert metrics["confusion_matrix"]["class_names"] == classes
        assert metrics["metrics"]["test_samples"] == source["experiment"]["split_counts"]["test"]
        assert sum(map(sum, metrics["confusion_matrix"]["matrix"])) == metrics["metrics"]["test_samples"]


def test_notebook_compiles():
    import nbformat
    training = Path(__file__).resolve().parents[2] / "training"
    for name in ("plant_disease_training.ipynb", "agrovision_phase2_colab.ipynb", "agrovision_phase3_custom_cnn.ipynb",
                 "agrovision_phase4_full_colab.ipynb"):
        notebook = nbformat.read(training / name, as_version=4)
        nbformat.validate(notebook)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                compile(cell.source, f"{name}-cell-{index}", "exec")


def test_phase3_baseline_analytics_is_research_only():
    client = TestClient(create_app())
    inventory = client.get("/api/experiments").json()["experiments"]
    quick = next((item["id"] for item in inventory if item["mode"] == "QUICK"), None)
    query = {"experiment_id": quick} if quick else {}
    current = client.get("/api/metrics/custom_cnn", params=query)
    if current.status_code != 200 or not current.json()["metadata"].get("baseline_reference"):
        pytest.skip("Phase 3 artifacts are not active.")
    optimized = current.json()
    original_response = client.get("/api/metrics/custom_cnn_baseline", params=query)
    if not BASELINE_BACKUP.is_file():
        assert original_response.status_code == 404
        assert client.post("/api/predict", data={"model_id": "custom_cnn_baseline"},
                           files={"file": ("leaf.png", image_bytes())}).status_code == 404
        return
    assert original_response.status_code == 200
    original = original_response.json()
    assert original["research_only"] and original["name"] == "Original Custom CNN"
    assert optimized["name"] == "Optimized Custom CNN"
    assert original["metadata"]["split_sha256"] == optimized["metadata"]["split_sha256"]
    assert original["confusion_matrix"]["class_names"] == optimized["confusion_matrix"]["class_names"]
    assert original["metrics"]["accuracy"] < optimized["metrics"]["accuracy"]
    assert original["cpu_benchmark"]["median_ms"] > 0
    if optimized["cpu_benchmark"] is not None:
        assert original["cpu_benchmark"]["median_ms"] != optimized["cpu_benchmark"]["median_ms"]
    assert len(client.get("/api/models").json()) == 3
    response = client.post("/api/predict", data={"model_id": "custom_cnn_baseline"},
                           files={"file": ("leaf.png", image_bytes())})
    assert response.status_code == 404


def test_phase2_write_json_is_available(tmp_path):
    import ast
    import nbformat
    path = Path(__file__).resolve().parents[2] / "training" / "agrovision_phase2_colab.ipynb"
    notebook = nbformat.read(path, as_version=4)
    source = next(c.source for c in notebook.cells if c.cell_type == "code" and "def export_zip" in c.source)
    definitions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
                   and node.name in {"json_bytes", "write_json"}]
    scope = {"json": json}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    target = tmp_path / "nested" / "result.json"
    scope["write_json"](target, {"rows": 1686}, immutable=True)
    assert json.loads(target.read_bytes()) == {"rows": 1686}
    with pytest.raises(RuntimeError):
        scope["write_json"](target, {"rows": 0}, immutable=True)
