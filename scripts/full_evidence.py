"""Read the measured release artifacts for the report, slides and revision sheet."""
import json
from pathlib import Path

from backend.app.config import ARTIFACTS
from backend.app.services.artifacts import cpu_benchmark_path, experiment_bundles, original_cnn_metrics, read_json

NAMES = {"custom_cnn": "Custom CNN", "mobilenetv2": "MobileNetV2", "resnet50": "ResNet50"}


def read_evidence():
    _, installed = experiment_bundles(ARTIFACTS)
    evidence = {"student": read_json(ARTIFACTS.parent / "data/student_info.json"), "experiments": {}}
    for mode in ("QUICK", "FULL"):
        path, metadata = next((item for item in installed.values() if item[1]["mode"].upper() == mode))
        models = {}
        for model_id, name in NAMES.items():
            model = path / "models" / model_id
            spec = read_json(model / "metadata.json")
            metrics = read_json(model / "metrics.json")
            metrics.pop("benchmark", None)
            research = metrics.pop("research", {})
            paired = research.get("paired_shared_test")
            models[model_id] = {
                "name": name, **metrics, "metadata": {
                    key: spec[key] for key in ("best_epoch", "runtime", "validation_selection") if key in spec
                },
                "history": read_json(model / "history.json"),
                "matrix": read_json(model / "confusion_matrix.json")["matrix"],
                "report": read_json(model / "classification_report.json"),
                "cpu": read_json(cpu_benchmark_path(ARTIFACTS, spec, "release-v1")),
                **{key: {k: v for k, v in research[key].items() if k in
                         ("accuracy", "macro_f1", "test_samples", "class_indices_scored")}
                   for key in ("shared_test", "quick_shared_test", "independent_test") if key in research},
                **({"paired": {key: paired[key] for key in ("accuracy_delta", "accuracy_delta_ci", "full_only_correct", "quick_only_correct")}}
                   if paired else {}),
            }
        evidence["experiments"][mode] = {"dataset": metadata, "models": models, "path": str(path)}
        if mode == "QUICK":
            spec = read_json(path / "models/custom_cnn/metadata.json")
            evidence["baseline"] = original_cnn_metrics(path, spec)
    return evidence


if __name__ == "__main__":
    import sys
    Path(sys.argv[1]).write_text(json.dumps(read_evidence(), ensure_ascii=False), encoding="utf-8")
