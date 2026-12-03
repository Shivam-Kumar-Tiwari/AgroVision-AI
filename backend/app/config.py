from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("AGROVISION_ARTIFACTS_DIR", ROOT / "artifacts")).resolve()
DATA = ROOT / "data"
FRONTEND = ROOT / "frontend" / "dist"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
IMAGE_SIZE = (224, 224)
MODEL_NAMES = {"mobilenetv2": "MobileNetV2", "custom_cnn": "Custom CNN", "resnet50": "ResNet50"}
INPUT_SPEC = {
    "shape": [224, 224, 3],
    "color": "RGB",
    "range": [0, 255],
    "resize": "pillow_bilinear",
    "orientation": "exif_transpose",
    "preprocessing_embedded": True,
}
