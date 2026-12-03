"""Export private ONNX candidates and compare them with a frozen Keras snapshot."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
from PIL import Image, ImageOps

from backend.app.services.inference import decode_leaf


MODELS = ("custom_cnn", "mobilenetv2", "resnet50")


def read_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def held_out_rows(rows, classes, count):
    by_class = {name: [] for name in classes}
    for row in rows:
        if row["split"] == "test":
            by_class[row["class_id"]].append(row)
    result = []
    for name, candidates in by_class.items():
        distinct = {}
        for row in sorted(candidates, key=lambda row: row["sha256_rgb"]):
            distinct.setdefault(row["group"], row)
        if len(distinct) < count:
            raise ValueError(f"Too few distinct test groups for {name}.")
        result.extend(list(distinct.values())[:count])
    return result


def verified_pixels(root, rows):
    images = []
    for row in rows:
        raw = (root / row["path"]).read_bytes()
        with Image.open(BytesIO(raw)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if digest != row["sha256_rgb"]:
            raise ValueError(f"Decoded RGB hash differs for {row['path']}.")
        images.append(decode_leaf(raw))
    return np.stack(images)


def predict_all(keras, session, pixels):
    # Use the same concrete execution path and NHWC input for both engines.
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    batches = np.array_split(pixels, (len(pixels) + 7) // 8)
    started = perf_counter()
    reference = np.concatenate([keras(batch, training=False).numpy() for batch in batches])
    keras_seconds = perf_counter() - started
    started = perf_counter()
    candidate = np.concatenate([session.run([output_name], {input_name: batch})[0] for batch in batches])
    return reference, candidate, keras_seconds, perf_counter() - started


def export_one(bundle, experiment, model_id, classes, rows, pixels, output, existing):
    original = bundle / "models" / model_id / "model.keras"
    expected = read_json(bundle / "manifest.json")["files"][original.relative_to(bundle).as_posix()]
    if sha256(original) != expected:
        raise ValueError(f"Original model hash mismatch for {model_id}.")
    if read_json(original.parent / "class_names.json") != classes:
        raise ValueError(f"Class order mismatch for {model_id}.")
    prefix = output / f"{experiment}-{model_id}"
    target = prefix.with_suffix(".onnx")
    draft = prefix.with_suffix(".pending")
    keras = tf.keras.models.load_model(original, compile=False, safe_mode=True)
    signature = [tf.TensorSpec((None, 224, 224, 3), tf.float32, name="rgb")]

    @tf.function(input_signature=signature, autograph=False)
    def predict(batch):
        return tf.identity(keras(batch, training=False), name="scores")

    if existing is None:
        tf2onnx.convert.from_function(predict, input_signature=signature, opset=17, output_path=str(draft))
        candidate_path = draft
    else:
        candidate_path = existing / target.name
        prior = read_json(candidate_path.with_suffix(".parity.json"))["summary"]
        if prior["keras_sha256"] != expected or prior["onnx_sha256"] != sha256(candidate_path):
            raise ValueError(f"Existing conversion does not match the recorded hashes: {model_id}.")
    onnx.checker.check_model(str(candidate_path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 2
    session = ort.InferenceSession(str(candidate_path), sess_options=options, providers=["CPUExecutionProvider"])
    reference, candidate, keras_seconds, onnx_seconds = predict_all(keras, session, pixels)
    expected_shape = (len(rows), len(classes))
    if reference.shape != expected_shape or candidate.shape != expected_shape:
        raise ValueError("Model output differs from the expected test and class dimensions.")
    for scores in (reference, candidate):
        if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Model output is not a normalized probability distribution.")
    original_labels = reference.argmax(axis=1)
    conversion_labels = candidate.argmax(axis=1)
    top3_reference = reference.argsort(axis=1)[:, -3:][:, ::-1]
    top3_candidate = candidate.argsort(axis=1)[:, -3:][:, ::-1]
    labels = np.asarray([classes.index(row["class_id"]) for row in rows])
    diff = np.abs(reference - candidate)
    result = {
        "experiment_id": experiment,
        "model_id": model_id,
        "input_name": session.get_inputs()[0].name,
        "output_name": session.get_outputs()[0].name,
        "num_samples": len(rows),
        "num_classes": len(classes),
        "keras_sha256": expected,
        "onnx_sha256": sha256(candidate_path),
        "onnx_bytes": candidate_path.stat().st_size,
        "keras_seconds": keras_seconds,
        "onnx_cpu_seconds": onnx_seconds,
        "top1_agreement": float((original_labels == conversion_labels).mean()),
        "top3_ordered_agreement": float((top3_reference == top3_candidate).all(1).mean()),
        "keras_accuracy_on_fixture": float((original_labels == labels).mean()),
        "onnx_accuracy_on_fixture": float((conversion_labels == labels).mean()),
        "mean_absolute_probability_difference": float(diff.mean()),
        "max_absolute_probability_difference": float(diff.max()),
        "keras_version": tf.keras.__version__,
        "tensorflow_version": tf.__version__,
        "onnxruntime_version": ort.__version__,
        "tf2onnx_version": tf2onnx.__version__,
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    if result["top1_agreement"] != 1 or result["max_absolute_probability_difference"] > 1e-3:
        raise ValueError(f"ONNX candidate failed its parity gate: {model_id}.")
    if existing is None:
        draft.replace(target)
    fixture = {
        "summary": result,
        "class_names": classes,
        "samples": [{"relative_path": row["path"], "class_id": row["class_id"],
                     "sha256_rgb": row["sha256_rgb"], "keras_scores": scores.tolist()}
                    for row, scores in zip(rows, reference, strict=True)],
    }
    prefix.with_suffix(".parity.json").write_text(json.dumps(fixture, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path, help="Original PlantVillage color directory")
    parser.add_argument("--output", required=True, type=Path, help="Ignored private output directory")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--reference-experiment", help="Select a common, identically held-out test panel")
    parser.add_argument("--existing-onnx", type=Path, help="Verify previous exports and write only new parity reports")
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    registry = read_json(args.artifacts / "experiments.json")
    bundle = args.artifacts / "runs" / registry[args.experiment]
    data = bundle / "dataset"
    classes = read_json(data / "dataset_metadata.json")["class_names"]
    local_rows = read_json(data / "split_manifest.json")
    reference = args.reference_experiment or args.experiment
    reference_data = args.artifacts / "runs" / registry[reference] / "dataset"
    if read_json(reference_data / "dataset_metadata.json")["class_names"] != classes:
        raise ValueError("Reference experiment uses a different class order.")
    local_test = { (row["path"], row["sha256_rgb"], row["class_id"])
                   for row in local_rows if row["split"] == "test" }
    rows = held_out_rows(read_json(reference_data / "split_manifest.json"), classes, args.per_class)
    if any((row["path"], row["sha256_rgb"], row["class_id"]) not in local_test for row in rows):
        raise ValueError("The selected panel is not identically held out in the target experiment.")
    pixels = verified_pixels(args.dataset, rows)
    args.output.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        export_one(bundle, args.experiment, model_id, classes, rows, pixels, args.output, args.existing_onnx)
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()
