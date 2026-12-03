"""Streaming training, transfer learning and interruption-safe Drive checkpoints."""
import gc
import hashlib
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, BadZipFile

import keras
import numpy as np
import tensorflow as tf
from keras import layers
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

from phase4_data import SEED, file_sha256, json_bytes, read_json, write_json

SIZE = (224, 224)
MODEL_NAMES = {"custom_cnn": "Optimized Custom CNN", "mobilenetv2": "MobileNetV2", "resnet50": "ResNet50"}
RATES = {"scratch": 5e-4, "head": 5e-4, "mobilenetv2_fine": 2e-5, "resnet50_fine": 1e-5}


def pixels(path):
    with Image.open(os.fsdecode(path)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(rgb.resize(SIZE, Image.Resampling.BILINEAR), dtype="float32")


def make_dataset(root, records, class_names, batch_size, *, shuffle_seed=None):
    index = {name: i for i, name in enumerate(class_names)}
    paths = [str(root / row["path"]) for row in records]
    labels = [index[row["class_id"]] for row in records]
    stream = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle_seed is not None:
        stream = stream.shuffle(len(records), seed=shuffle_seed, reshuffle_each_iteration=False)

    @tf.autograph.experimental.do_not_convert
    def load(path, label):
        image = tf.numpy_function(pixels, [path], tf.float32)
        image.set_shape((*SIZE, 3))
        return image, label

    return stream.map(load, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def model_graph(model_id, num_classes, *, imagenet=False):
    if model_id not in MODEL_NAMES:
        raise ValueError(f"Unsupported model: {model_id}")
    image = keras.Input((*SIZE, 3), dtype="float32", name="rgb_pixels")
    x = keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED, dtype="float32"),
        layers.RandomRotation(0.05, seed=SEED + 1, dtype="float32"),
        layers.RandomZoom(0.08, seed=SEED + 2, dtype="float32"),
        layers.RandomTranslation(0.04, 0.04, seed=SEED + 3, dtype="float32"),
        layers.RandomBrightness(0.04, value_range=(0, 255), seed=SEED + 4, dtype="float32"),
        layers.RandomContrast(0.08, value_range=(0, 255), seed=SEED + 5, dtype="float32"),
    ], name="augmentation")(image)
    if model_id == "custom_cnn":
        x = layers.Rescaling(1 / 255, dtype="float32", name="rgb_unit")(x)
        for block, filters in enumerate((32, 64, 128, 256)):
            for conv in range(2):
                x = layers.Conv2D(filters, 3, strides=2 if block == conv == 0 else 1,
                                  padding="same", use_bias=False)(x)
                x = layers.BatchNormalization()(x)
                x = layers.ReLU()(x)
            x = layers.MaxPooling2D()(x)
    else:
        weights = "imagenet" if imagenet else None
        if model_id == "mobilenetv2":
            x = layers.Rescaling(1 / 127.5, offset=-1, dtype="float32", name="rgb_signed")(x)
            raw = keras.applications.MobileNetV2(include_top=False, input_shape=(*SIZE, 3), weights=weights)
        else:
            # Standard ResNet caffe transform: RGB -> BGR, then subtract BGR means.
            bgr = np.eye(3, dtype="float32")[:, ::-1].reshape(1, 1, 3, 3)
            x = layers.Conv2D(3, 1, trainable=False, dtype="float32", name="bgr_centered",
                              kernel_initializer=keras.initializers.Constant(bgr),
                              bias_initializer=keras.initializers.Constant([-103.939, -116.779, -123.68]))(x)
            raw = keras.applications.ResNet50(include_top=False, input_shape=(*SIZE, 3), weights=weights)
        backbone = keras.Model(raw.input, raw.output, name="backbone")
        backbone.trainable = False
        x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    if model_id == "custom_cnn":
        x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35 if model_id == "custom_cnn" else 0.25, seed=SEED + 6)(x)
    return keras.Model(image, layers.Dense(num_classes, activation="softmax", dtype="float32", name="probabilities")(x),
                       name=model_id)


def unfreeze_upper(model, model_id):
    backbone = model.get_layer("backbone")
    prefix = "block_13_" if model_id == "mobilenetv2" else "conv5_block1_"
    start = next(i for i, layer in enumerate(backbone.layers) if layer.name.startswith(prefix))
    backbone.trainable = True
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= start and not isinstance(layer, layers.BatchNormalization)
    if not backbone.trainable_weights:
        raise ValueError("Fine-tuning selected no trainable weights.")


def compile_for_stage(model, model_id, stage):
    learning_rate = RATES[f"{model_id}_fine" if stage == "fine" else stage]
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"], jit_compile=False)


def best_epoch(history):
    return min(history, key=lambda item: (item["val_loss"], item["epoch"]))


def valid_checkpoint(path, record):
    if not path.is_file() or file_sha256(path) != record["checkpoint_sha256"]:
        return False
    try:
        with ZipFile(path) as archive:
            return "config.json" in archive.namelist()
    except BadZipFile:
        return False


def recover_checkpoint(directory):
    journal = directory / "history.json"
    if not journal.is_file():
        return []
    history = read_json(journal)
    if not history or [row["epoch"] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError(f"Missing or inconsistent epoch history in {journal}.")
    for record in reversed(history):
        if not valid_checkpoint(directory / record["checkpoint"], record):
            continue
        recovered = history[:record["epoch"]]
        best = best_epoch(recovered)
        if not valid_checkpoint(directory / best["checkpoint"], best):
            raise ValueError(f"The best validation checkpoint is damaged in {directory}. Restore its saved Drive copy.")
        if len(recovered) != len(history):
            print(f"Recovered intact epoch {record['epoch']} in {directory.name} after an incomplete or damaged save.")
            write_json(journal, recovered)
        return recovered
    raise ValueError(f"No intact committed checkpoint in {directory}. Restore a copy or choose a new configuration.")


def publish_checkpoint(local, directory, history, details):
    filename = f"epoch-{details['epoch']:03d}.keras"
    pending = directory / f".{filename}.pending"
    with local.open("rb") as source, pending.open("wb") as out:
        shutil.copyfileobj(source, out)
        out.flush()
        os.fsync(out.fileno())
    checksum = file_sha256(local)
    if file_sha256(pending) != checksum:
        raise OSError("Drive checkpoint checksum mismatch.")
    with ZipFile(pending) as archive:
        if "config.json" not in archive.namelist():
            raise ValueError("Keras checkpoint configuration is missing.")
    pending.replace(directory / filename)
    row = {**details, "checkpoint": filename, "checkpoint_sha256": checksum}
    write_json(directory / "history.json", history + [row])
    history.append(row)
    # Retain a fallback and the previous best in case the newly committed file is lost.
    keep = {entry["checkpoint"] for entry in history[-2:]} | {best_epoch(history)["checkpoint"]}
    if len(history) > 1:
        keep.add(best_epoch(history[:-1])["checkpoint"])
    for path in directory.glob("epoch-*.keras"):
        if path.name not in keep:
            path.unlink()


def callback_state(callback, fields):
    state = {}
    for field in fields:
        value = getattr(callback, field, None)
        state[field] = float(value) if value is not None and np.isfinite(value) else None
    return state


CALLBACK_FIELDS = (("best", "wait", "cooldown_counter"), ("best", "wait", "best_epoch"))


class RestoreCallbackState(keras.callbacks.Callback):
    def __init__(self, callbacks, history):
        super().__init__()
        self.callbacks = callbacks
        self.history = history

    def on_train_begin(self, logs=None):
        if self.history:
            for cb, state in zip(self.callbacks, self.history[-1]["callback_state"]):
                for key, value in state.items():
                    if value is not None:
                        setattr(cb, key, value if key == "best" else int(value))


def resource_usage():
    values = {}
    try:
        import psutil
        process = psutil.Process()
        values["ram_process_mb"] = round(process.memory_info().rss / 1e6, 1)
        values["ram_available_mb"] = round(psutil.virtual_memory().available / 1e6, 1)
    except ImportError:
        pass
    try:
        memory = tf.config.experimental.get_memory_info("GPU:0")
        values["gpu_peak_allocated_mb"] = round(memory["peak"] / 1e6, 1)
    except (ValueError, RuntimeError):
        pass
    return values


def optimizer_lr(model):
    return float(keras.ops.convert_to_numpy(model.optimizer.learning_rate))


class DriveJournal(keras.callbacks.Callback):
    def __init__(self, local, directory, history, callbacks, batch_size):
        super().__init__()
        self.local, self.directory, self.history = local, directory, history
        self.callbacks, self.batch_size = callbacks, batch_size

    def on_epoch_begin(self, epoch, logs=None):
        self.started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        row = {name: float(logs[name]) for name in ("loss", "val_loss", "accuracy", "val_accuracy")}
        row.update(epoch=epoch + 1, seconds=time.perf_counter() - self.started, batch_size=self.batch_size,
                   learning_rate=optimizer_lr(self.model), stopped=bool(self.model.stop_training),
                   callback_state=[callback_state(cb, fields) for cb, fields in zip(self.callbacks, CALLBACK_FIELDS)],
                   resources=resource_usage())
        publish_checkpoint(self.local, self.directory, self.history, row)
        print(f"Drive saved epoch {row['epoch']} | {row['seconds']:.1f}s | lr {row['learning_rate']:.3g} | {row['resources']}")


def class_weights(records, class_names):
    counts = Counter(row["class_id"] for row in records)
    raw = {i: 1 / np.sqrt(counts[name]) for i, name in enumerate(class_names)}
    mean = sum(raw[i] * counts[name] for i, name in enumerate(class_names)) / len(records)
    return {i: float(weight / mean) for i, weight in raw.items()}


def out_of_memory(error):
    return isinstance(error, (tf.errors.ResourceExhaustedError, MemoryError)) or (
        isinstance(error, tf.errors.InternalError) and any(term in str(error).lower()
                                                          for term in ("oom", "out of memory", "alloc"))
    )


def fit_stage(model_id, stage, limit, directory, scratch, root, records, class_names, config, head_checkpoint=None):
    directory.mkdir(parents=True, exist_ok=True)
    local = scratch / f"{model_id}-{stage}.keras"
    batch_sizes = [size for size in (32, 16, 8) if size <= config["batch_size"]]
    training_weights = class_weights(records["train"], class_names) if config["class_balance"] == "sqrt" else None
    for batch in batch_sizes:
        history = recover_checkpoint(directory)
        if history and (len(history) >= limit or history[-1]["stopped"]):
            return history
        if history and batch > history[-1]["batch_size"]:
            continue
        keras.backend.clear_session()
        gc.collect()
        keras.mixed_precision.set_global_policy(config["fit_policy"])
        keras.utils.set_random_seed(SEED + len(history))
        model = None
        try:
            if history:
                model = keras.models.load_model(directory / history[-1]["checkpoint"], safe_mode=True)
                if not np.isclose(optimizer_lr(model), history[-1]["learning_rate"], rtol=1e-5):
                    raise ValueError("Restored optimizer learning rate does not match the committed checkpoint.")
                print(f"Resuming {model_id} {stage} from epoch {len(history)} with batch {batch}.")
            else:
                if stage == "fine":
                    model = keras.models.load_model(head_checkpoint, compile=False, safe_mode=True)
                    unfreeze_upper(model, model_id)
                else:
                    model = model_graph(model_id, len(class_names), imagenet=stage == "head")
                compile_for_stage(model, model_id, stage)
            # Fit one deterministic epoch at a time so the shuffle seed survives a disconnect.
            plateau = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5, patience=3, min_lr=1e-7)
            early = keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=8 if stage == "scratch" else 5)
            callbacks = [
                plateau, early, RestoreCallbackState((plateau, early), history),
                keras.callbacks.ModelCheckpoint(str(local)), DriveJournal(local, directory, history, (plateau, early), batch),
            ]
            validation = make_dataset(root, records["validation"], class_names, batch)
            while len(history) < limit and not (history and history[-1]["stopped"]):
                epoch = len(history)
                stream = make_dataset(root, records["train"], class_names, batch, shuffle_seed=SEED + epoch)
                model.fit(stream, validation_data=validation, initial_epoch=epoch, epochs=epoch + 1,
                          callbacks=callbacks, verbose=2, class_weight=training_weights)
            return history
        except (tf.errors.OpError, MemoryError) as error:
            if not out_of_memory(error) or batch == batch_sizes[-1]:
                raise
            print(f"Memory limit at batch {batch}; retrying at a smaller batch from the last committed epoch.")
        finally:
            del model
    raise RuntimeError("No viable batch size remained.")


def deployment_model(model_id, stage, checkpoint, num_classes):
    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy("float32")
    source = keras.models.load_model(checkpoint, compile=False, safe_mode=True)
    model = model_graph(model_id, num_classes)
    if stage == "fine":
        unfreeze_upper(model, model_id)
    model.set_weights(source.get_weights())
    return model


def validation_scores(model, root, records, class_names, batch_size):
    stream = make_dataset(root, records, class_names, batch_size)
    probabilities = model.predict(stream, verbose=0)
    name_to_index = {name: i for i, name in enumerate(class_names)}
    true = np.asarray([name_to_index[row["class_id"]] for row in records])
    predicted = probabilities.argmax(axis=1)
    return {"accuracy": float(np.mean(true == predicted)),
            "macro_f1": float(f1_score(true, predicted, labels=np.arange(len(class_names)), average="macro", zero_division=0))}


def train_and_lock(model_id, experiment, scratch, root, rows, metadata, config):
    class_names = metadata["class_names"]
    records = {name: [row for row in rows if row["split"] == name] for name in ("train", "validation")}
    model_config = dict(config, model_id=model_id, split_sha256=metadata["split_sha256"],
                        tensorflow=tf.__version__, keras=keras.__version__, protocol="full-phase4-v1")
    run_id = "phase4-" + hashlib.sha256(json_bytes(model_config)).hexdigest()[:12]
    run = experiment / "training" / model_id / run_id
    lock = experiment / "training" / model_id / "heldout_selection.json"
    if lock.exists():
        selection = read_json(lock)
        if selection["run_id"] != run_id:
            raise ValueError("A checkpoint is already locked for held-out testing. Restore the exact configuration.")
        print(f"Reusing the locked {model_id} validation winner.")
        return selection
    write_json(run / "config.json", model_config, immutable=True)
    first = "scratch" if model_id == "custom_cnn" else "head"
    stages = [(first, config["cnn_epochs"] if first == "scratch" else config["head_epochs"])]
    if first == "head" and config["fine_tune"]:
        stages.append(("fine", config["fine_epochs"]))
    results, head_checkpoint, combined = [], None, []
    for stage, limit in stages:
        if stage == "fine" and results[0]["macro_f1"] >= 0.995:
            print("Skipping fine-tuning because head-only validation macro F1 is at least 0.995.")
            break
        history = fit_stage(model_id, stage, limit, run / stage, scratch, root, records, class_names, config, head_checkpoint)
        best = best_epoch(history)
        checkpoint = run / stage / best["checkpoint"]
        if stage == "head":
            head_checkpoint = checkpoint
        model = deployment_model(model_id, stage, checkpoint, len(class_names))
        scores = validation_scores(model, root, records["validation"], class_names, min(config["batch_size"], history[-1]["batch_size"]))
        del model
        results.append(dict(scores, stage=stage, epoch=best["epoch"], val_loss=best["val_loss"],
                            checkpoint=checkpoint.relative_to(experiment).as_posix(), checkpoint_sha256=best["checkpoint_sha256"]))
        offset = len(combined)
        combined.extend({**row, "epoch": offset + row["epoch"], "stage_epoch": row["epoch"], "stage": stage} for row in history)
    winner = max(results, key=lambda result: (result["macro_f1"], -result["val_loss"]))
    write_json(run / "history.json", combined, immutable=True)
    selection = {"run_id": run_id, "winner": winner, "validation_candidates": results,
                 "config": model_config, "history": (run / "history.json").relative_to(experiment).as_posix()}
    write_json(lock, selection, immutable=True)
    print("Validation-selected stage:", winner)
    return selection
