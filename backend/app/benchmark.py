import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import ARTIFACTS, MODEL_NAMES
from .services.artifacts import active_bundle, cpu_benchmark_path, model_display_name, model_metadata, read_json
from .services.inference import Models, decode_leaf


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def benchmark_inputs(bundle, shared):
    dataset = bundle / "dataset"
    listed = read_json(dataset / "samples.json")
    if shared:
        labels = ("Apple___Apple_scab", "Grape___Black_rot", "Tomato___Early_blight")
        listed = [next(sample for sample in listed if sample["class_id"] == label) for label in labels]
    else:
        listed = listed[:1]
    files = [(dataset / "samples" / row["filename"]).read_bytes() for row in listed]
    return files, [{"class_id": row["class_id"], "source": row["source"], "sha256": hashlib.sha256(raw).hexdigest()}
                   for row, raw in zip(listed, files)]


def check_full_transform(model, model_id, raw, keras):
    """Check the real saved graph against the corresponding preprocessing reference."""
    pixels = decode_leaf(raw)[None]
    if model_id == "custom_cnn":
        layer, reference = "rgb_unit", pixels / 255
    elif model_id == "mobilenetv2":
        layer, reference = "rgb_signed", keras.applications.mobilenet_v2.preprocess_input(pixels.copy())
    else:
        layer, reference = "bgr_centered", keras.applications.resnet50.preprocess_input(pixels.copy())
    graph = keras.Model(model.input, model.get_layer(layer).output)
    np.testing.assert_allclose(graph(pixels, training=False).numpy(), reference, rtol=0, atol=2e-5)


def main():
    parser = argparse.ArgumentParser(description="Benchmark imported models on the local CPU.")
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--output-root", type=Path, default=ARTIFACTS)
    parser.add_argument("--shared-inputs", type=Path, help="Use the same three shared FULL test images for a release comparison.")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    bundle = args.bundle or active_bundle(ARTIFACTS)
    if not (bundle / "dataset" / "samples.json").is_file():
        parser.exit(1, "Import an evaluated bundle with held-out samples first.\n")
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "2"
    import keras
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    images, identities = benchmark_inputs(args.shared_inputs or bundle, bool(args.shared_inputs))
    registry = Models()
    for model_id in ([args.model] if args.model else MODEL_NAMES):
        spec = model_metadata(bundle, model_id)
        if spec is None:
            continue
        metadata, _ = spec
        model, _, names = registry.load(bundle, model_id)
        folder = bundle / "models" / model_id
        stats = read_json(folder / "metrics.json")
        file_bytes = (folder / "model.keras").stat().st_size
        if model.count_params() != stats["parameters"] or file_bytes != round(stats["model_size_mb"] * 1e6):
            raise ValueError(f"{model_id} parameter count or file size disagrees with the evaluation.")
        samples, examples = [], []
        with tf.device("/CPU:0"):
            if metadata["training_mode"].upper() == "FULL":
                check_full_transform(model, model_id, images[0], keras)
            for index in range(35):
                start = perf_counter()
                scores = model(decode_leaf(images[index % len(images)])[None], training=False).numpy()[0]
                elapsed = 1000 * (perf_counter() - start)
                if (scores.dtype != np.float32 or scores.shape != (len(names),) or not np.isfinite(scores).all()
                        or not np.isclose(scores.sum(), 1.0, atol=1e-5) or (scores < 0).any()):
                    raise ValueError("Model returned invalid softmax probabilities.")
                if index < len(images):
                    examples.append({"class_id": names[int(scores.argmax())], "confidence": float(scores.max())})
                if index >= 5:
                    samples.append(elapsed)
        result = {"model_id": model_id, "experiment_id": metadata["experiment_id"], "device_type": "CPU",
                  "hardware": cpu_name(), "logical_cpus": os.cpu_count(), "os": platform.platform(),
                  "python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__,
                  "threads": {"intra_op": args.threads, "inter_op": 2}, "batch_size": 1, "warmups": 5, "runs": 30,
                  "inputs": identities, "sample_predictions": examples, "model_bytes": file_bytes,
                  "parameters": model.count_params(), "latencies_ms": samples,
                  "timing": "In-memory JPEG decoding, EXIF/RGB resize, forward pass and synchronized probabilities",
                  "protocol": "release-v1" if args.shared_inputs else "single-held-out",
                  "includes_image_preprocessing": True, "median_ms": float(np.median(samples)),
                  "p95_ms": float(np.percentile(samples, 95))}
        path = cpu_benchmark_path(args.output_root, metadata, "release-v1" if args.shared_inputs else None)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"{metadata['training_mode']} {model_display_name(model_id, metadata)}: {result['median_ms']:.2f} ms median / {result['p95_ms']:.2f} ms p95")


if __name__ == "__main__":
    main()
