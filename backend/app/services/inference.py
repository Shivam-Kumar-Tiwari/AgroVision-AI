from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ..config import IMAGE_SIZE, MAX_PIXELS
from .artifacts import ArtifactError, model_metadata


class InputError(ValueError):
    pass


def decode_leaf(raw: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise InputError("Upload a valid JPG or PNG image.")
            if image.width * image.height > MAX_PIXELS:
                raise InputError("This image exceeds the 20-megapixel limit.")
            image.verify()
        with Image.open(BytesIO(raw)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return np.asarray(rgb.resize(IMAGE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise InputError("The image is unreadable, damaged, or too large to decode.") from exc


class Models:
    def __init__(self):
        self._lock = Lock()
        self._cache = OrderedDict()
        self._failed = set()

    @staticmethod
    def _key(bundle: Path, model_id: str):
        path = bundle / "models" / model_id / "model.keras"
        stat = path.stat()
        return path, stat.st_mtime_ns, stat.st_size

    def status(self, bundle: Path, model_id: str):
        key = self._key(bundle, model_id)
        with self._lock:
            if key in self._cache:
                return "ready"
            return "error" if key in self._failed else "installed"

    def load(self, bundle: Path, model_id: str):
        spec = model_metadata(bundle, model_id)
        if spec is None:
            raise ArtifactError(f"{model_id} has no imported trained model.")
        metadata, names = spec
        key = self._key(bundle, model_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            if key in self._failed:
                raise ArtifactError("The model failed to load. Check its bundle and TensorFlow version.")
            try:
                import tensorflow as tf
                with tf.device("/CPU:0"):
                    model = tf.keras.models.load_model(key[0], compile=False, safe_mode=True)
                    if (len(model.inputs) != 1 or len(model.outputs) != 1
                            or tuple(model.input_shape) != (None, *IMAGE_SIZE, 3)
                            or tuple(model.output_shape) != (None, len(names))):
                        raise ValueError("Tensor shapes differ from the manifest.")
                    tf_dtype = tf.as_dtype(model.outputs[0].dtype)
                    if tf_dtype != tf.float32:
                        raise ValueError("The output is not float32.")
            except Exception as exc:
                self._failed.add(key)
                raise ArtifactError("The model failed to load. Check its bundle and TensorFlow version.") from exc
            entry = (model, metadata, names)
            self._cache[key] = entry
            if len(self._cache) > 2:
                self._cache.popitem(last=False)
            return entry

    def predict(self, bundle: Path, model_id: str, rgb: np.ndarray):
        model, metadata, names = self.load(bundle, model_id)
        import tensorflow as tf
        with tf.device("/CPU:0"):
            started = perf_counter()
            scores = np.asarray(model(rgb[None], training=False), dtype=np.float64)[0]
            inference_ms = (perf_counter() - started) * 1000
        if (scores.shape != (len(names),) or not np.isfinite(scores).all()
                or not np.isclose(scores.sum(), 1.0, atol=1e-5) or scores.min() < 0 or scores.max() > 1):
            raise ArtifactError("The model returned invalid probabilities.")
        return metadata, names, scores, inference_ms
