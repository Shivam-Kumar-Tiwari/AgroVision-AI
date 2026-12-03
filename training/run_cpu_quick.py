"""Run the notebook's Quick MobileNetV2 experiment on CPU from a public dataset ZIP."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_zip", type=Path)
    args = parser.parse_args()
    archive = args.dataset_zip.resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "5")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("KERAS_HOME", str(root / ".cache" / "keras"))
    notebook = json.loads(Path(__file__).with_name("plant_disease_training.ipynb").read_text(encoding="utf-8"))
    scope = {"__name__": "__main__", "DATASET_ZIP": str(archive)}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        if index == 2:
            code = (code.replace('SOURCE = "KAGGLE"', 'SOURCE = "ZIP"')
                    .replace('LOCAL_PATH = ""', "LOCAL_PATH = DATASET_ZIP")
                    .replace("ALLOW_CPU = False", "ALLOW_CPU = True")
                    .replace("TRAIN_CUSTOM_CNN = True", "TRAIN_CUSTOM_CNN = False")
                    .replace("TRAIN_RESNET50 = True", "TRAIN_RESNET50 = False"))
        if code.startswith("for model_id, label in MODEL_NAMES.items()"):
            break
        exec(compile(code, f"notebook-cell-{index}", "exec"), scope)


if __name__ == "__main__":
    main()
