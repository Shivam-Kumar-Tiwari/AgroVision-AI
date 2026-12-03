import logging

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import ARTIFACTS, DATA, FRONTEND, MAX_UPLOAD_BYTES, MODEL_NAMES
from .schemas import ClassPrediction, Health, ModelStatus, Prediction
from .services.artifacts import (
    BASELINE_ID, ArtifactError, cpu_benchmark_path, experiment_bundles, model_display_name,
    model_metadata, optional_json, original_cnn_metrics, read_json,
)
from .services.inference import InputError, Models, decode_leaf

log = logging.getLogger(__name__)


def create_app(artifact_root=ARTIFACTS):
    app = FastAPI(title="AgroVision AI", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(?:localhost|127\.0\.0\.1)(?::\d+)?",
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    models = Models()
    catalog = {record["class_id"]: record for record in read_json(DATA / "diseases.json")}

    def snapshots():
        try:
            return experiment_bundles(artifact_root)
        except (ValueError, AttributeError, OSError) as exc:
            raise HTTPException(503, "The experiment references are unreadable.") from exc

    def bundle(experiment_id=None):
        default, installed = snapshots()
        if experiment_id is None:
            return default
        if experiment_id not in installed:
            raise HTTPException(404, "This experiment is unavailable.")
        return installed[experiment_id][0]

    def summary(root, model_id, verify):
        entry = ModelStatus(id=model_id, name=MODEL_NAMES[model_id], status="missing")
        try:
            spec = model_metadata(root, model_id)
            if spec is None:
                return entry
            metadata, classes = spec
            entry.name = model_display_name(model_id, metadata)
            entry.class_count = len(classes)
            entry.experiment_id = metadata["experiment_id"]
            if verify:
                models.load(root, model_id)
                entry.status = "ready"
            else:
                entry.status = models.status(root, model_id)
        except (ValueError, AttributeError, OSError):
            entry.status = "error"
            entry.message = "The artifact could not be verified. Reimport a compatible evaluated bundle."
        return entry

    @app.middleware("http")
    async def reject_oversized_request(request: Request, call_next):
        length = request.headers.get("content-length", "")
        if (request.url.path == "/api/predict" and length.isdecimal()
                and int(length) > MAX_UPLOAD_BYTES + 64 * 1024):
            return JSONResponse({"detail": "Maximum image size is 10 MB."}, status_code=413)
        return await call_next(request)

    @app.get("/api/health", response_model=Health)
    def health(experiment_id: str | None = None):
        root = bundle(experiment_id)
        metadata = optional_json(root / "dataset" / "dataset_metadata.json", {})
        statuses = [summary(root, model_id, False).status for model_id in MODEL_NAMES]
        return Health(experiment_id=metadata.get("experiment_id"),
                      installed_models=sum(s in {"installed", "ready"} for s in statuses))

    @app.get("/api/experiments")
    def experiments():
        default, installed = snapshots()
        return {
            "default_id": next((key for key, (path, _) in installed.items() if path == default), None),
            "experiments": [
                {"id": key, "mode": metadata["mode"].upper(),
                 "installed_models": sum(summary(path, model, False).status in {"ready", "installed"} for model in MODEL_NAMES)}
                for key, (path, metadata) in installed.items()
            ],
        }

    @app.get("/api/models", response_model=list[ModelStatus])
    def list_models(verify: bool = False, experiment_id: str | None = None):
        root = bundle(experiment_id)
        return [summary(root, model_id, verify) for model_id in MODEL_NAMES]

    @app.get("/api/dataset")
    def dataset(experiment_id: str | None = None):
        root = bundle(experiment_id) / "dataset"
        metadata = optional_json(root / "dataset_metadata.json")
        return {
            "benchmark": {"images": 54306, "species": 14, "classes": 38},
            "experiment": metadata,
            "distribution": optional_json(root / "class_distribution.json", []),
            "samples": optional_json(root / "samples.json", []),
        }

    @app.get("/api/samples/{filename}")
    def sample(filename: str, experiment_id: str | None = None):
        root = bundle(experiment_id) / "dataset"
        listed = optional_json(root / "samples.json", [])
        path = root / "samples" / filename
        if (not any(item["filename"] == filename for item in listed) or path.name != filename
                or path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not path.is_file()):
            raise HTTPException(404, "Held-out sample not available.")
        return FileResponse(path)

    def metric_detail(root, model_id):
        try:
            if model_id == BASELINE_ID:
                active_cnn = model_metadata(root, "custom_cnn")
                return original_cnn_metrics(root, active_cnn[0]) if active_cnn else None
            spec = model_metadata(root, model_id)
        except (ValueError, AttributeError, OSError):
            return None
        if spec is None:
            return None
        metadata, _ = spec
        model = root / "models" / model_id
        return {
            "model_id": model_id,
            "name": model_display_name(model_id, metadata),
            "metadata": metadata,
            "metrics": read_json(model / "metrics.json"),
            "history": read_json(model / "history.json"),
            "confusion_matrix": read_json(model / "confusion_matrix.json"),
            "classification_report": read_json(model / "classification_report.json"),
            "cpu_benchmark": (optional_json(cpu_benchmark_path(artifact_root, metadata, "release-v1"))
                              or optional_json(cpu_benchmark_path(artifact_root, metadata))),
        }

    @app.get("/api/metrics")
    def metrics(experiment_id: str | None = None):
        root = bundle(experiment_id)
        return [result for model_id in (*MODEL_NAMES, BASELINE_ID) if (result := metric_detail(root, model_id)) is not None]

    @app.get("/api/metrics/{model_id}")
    def metrics_for_model(model_id: str, experiment_id: str | None = None):
        result = metric_detail(bundle(experiment_id), model_id)
        if result is None:
            raise HTTPException(404, "Evaluated metrics are unavailable for this model.")
        return result

    @app.get("/api/diseases")
    def diseases():
        return list(catalog.values())

    @app.get("/api/diseases/{class_id}")
    def disease(class_id: str):
        if class_id not in catalog:
            raise HTTPException(404, "Class is unavailable in the disease library.")
        return catalog[class_id]

    def class_prediction(class_id, probability):
        species, disease_id = class_id.split("___", 1)
        healthy = disease_id.lower() == "healthy"
        record = catalog.get(class_id, {})
        return ClassPrediction(
            class_id=class_id, species=record.get("species", species.replace("_", " ")),
            disease=record.get("disease", disease_id.strip("_").replace("_", " ")),
            status="healthy" if healthy else "diseased", confidence=float(probability),
        )

    @app.post("/api/predict", response_model=Prediction)
    def predict(file: UploadFile = File(...), model_id: str = Form("mobilenetv2"),
                experiment_id: str | None = Form(None)):
        if model_id not in MODEL_NAMES:
            raise HTTPException(404, "Unknown model identifier.")
        root = bundle(experiment_id)
        raw = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Maximum image size is 10 MB.")
        try:
            pixels = decode_leaf(raw)
        except InputError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            metadata, names, scores, inference_ms = models.predict(root, model_id, pixels)
        except (ArtifactError, OSError) as exc:
            log.info("Prediction unavailable for %s: %s", model_id, exc)
            raise HTTPException(503, "This model is unavailable. Import a compatible evaluated model bundle.") from exc
        top = [class_prediction(names[index], scores[index]) for index in np.argsort(-scores, kind="stable")[:3]]
        return Prediction(
            model_id=model_id, model_name=model_display_name(model_id, metadata), experiment_id=metadata["experiment_id"],
            prediction=top[0], top_predictions=top, inference_ms=round(inference_ms, 2),
            warning="Low confidence. Check the image and seek an independent assessment." if top[0].confidence < 0.65 else None,
        )

    if (FRONTEND / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="ui-assets")

        @app.get("/", include_in_schema=False)
        @app.get("/detect", include_in_schema=False)
        @app.get("/comparison", include_in_schema=False)
        @app.get("/analytics", include_in_schema=False)
        @app.get("/library", include_in_schema=False)
        @app.get("/about", include_in_schema=False)
        def frontend():
            return FileResponse(FRONTEND / "index.html")

    return app


app = create_app()
