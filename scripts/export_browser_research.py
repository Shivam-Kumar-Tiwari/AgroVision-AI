"""Export measured API responses for the static research UI, without image bytes or model files."""

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def write(filename, value):
        (args.output / filename).write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n",
                                           encoding="utf-8")

    with TestClient(create_app(args.artifacts.resolve())) as client:
        inventory = client.get("/api/experiments").raise_for_status().json()
        if {entry["mode"] for entry in inventory["experiments"]} != {"QUICK", "FULL"}:
            raise ValueError("The export requires the verified QUICK and FULL snapshots.")
        for experiment in inventory["experiments"]:
            identifier = experiment["id"]
            query = {"experiment_id": identifier}
            get = lambda name: client.get(f"/api/{name}", params=query).raise_for_status().json()
            dataset = get("dataset")
            dataset["samples"] = []
            provenance = dataset["experiment"].get("provenance", {})
            dataset["experiment"] = {key: value for key, value in dataset["experiment"].items()
                                     if key in {"experiment_id", "mode", "selected_images", "valid_images", "raw_images",
                                                "invalid_images", "exact_duplicates_removed", "conflicting_group_images_removed",
                                                "class_count", "species_count", "split_counts", "split_sha256",
                                                "selected_images_with_source_leaf_id", "grouping_limit", "test_subsets",
                                                "independent_test_groups"}}
            dataset["experiment"]["provenance"] = {key: provenance.get(key) for key in ("provider", "identifier", "source_version")}
            metrics = get("metrics")
            for result in metrics:
                metadata = result["metadata"]
                result["metadata"] = {key: metadata[key] for key in ("experiment_id", "split_sha256", "training_mode", "best_epoch", "best_stage")
                                      if key in metadata}
                runtime = metadata.get("runtime", {})
                result["metadata"]["runtime"] = {key: runtime.get(key) for key in ("device", "precision")}
                benchmark = result.get("cpu_benchmark")
                if benchmark:
                    result["cpu_benchmark"] = {key: benchmark[key] for key in ("median_ms", "p95_ms", "hardware", "protocol")
                                               if key in benchmark}
            models = get("models")
            for model in models:
                model["status"] = "missing"
            experiment["installed_models"] = 0
            write(f"{identifier}.json", {"dataset": dataset, "metrics": metrics, "models": models})
        write("index.json", inventory)


if __name__ == "__main__":
    main()
