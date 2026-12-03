"""Assemble the frozen Phase 2 notebook and handoff from the Phase 1 baseline ZIP."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
DELIVERY = ROOT / "deliverables"
BASELINE = DELIVERY / "AgroVision_AI_MobileNetV2_Quick.zip"
NOTEBOOK = "agrovision_phase2_colab.ipynb"

SEED_BUNDLE = '''from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

seed_zip = Path(PHASE2_ZIP)
if not seed_zip.is_file():
    raise FileNotFoundError(f"Upload the Phase 2 ZIP to {seed_zip} before running this cell.")

with zipfile.ZipFile(seed_zip) as package:
    with package.open("baseline.zip") as source:
        baseline_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if baseline_hash != EXPECTED_BASELINE:
        raise ValueError("The Phase 1 baseline in the kit has changed.")
    with package.open("baseline.zip") as source, zipfile.ZipFile(source) as seed:
        manifest = json.loads(seed.read("manifest.json"))
        experiment_id = manifest["experiment_id"]
        if experiment_id != "quick-57dd22e00b33561e":
            raise ValueError("Unexpected baseline experiment.")
        experiment_dir = WORK / experiment_id
        bundle = experiment_dir / "bundle"
        dataset_dir = bundle / "dataset"
        for relative, checksum in manifest["files"].items():
            parts = PurePosixPath(relative).parts
            if any(part in {"/", ".", ".."} for part in parts):
                raise ValueError("Unexpected path in baseline.")
            target = bundle.joinpath(*parts)
            content = seed.read(relative)
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError(f"Invalid baseline member: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.read_bytes() != content:
                target.write_bytes(content)

dataset_metadata = json.loads((dataset_dir / "dataset_metadata.json").read_bytes())
provenance = dataset_metadata["provenance"]
split_payload = (dataset_dir / "split_manifest.json").read_bytes()
split_sha = hashlib.sha256(split_payload).hexdigest()
if split_sha != dataset_metadata["split_sha256"] or split_sha != EXPECTED_SPLIT:
    raise ValueError("Frozen partition checksum mismatch.")
rows = json.loads(split_payload)
CONFIG = json.loads((dataset_dir / "training_config.json").read_bytes())
class_names = json.loads((bundle / "models" / "mobilenetv2" / "class_names.json").read_bytes())
if class_names != dataset_metadata["class_names"] or len(set(class_names)) != 38:
    raise ValueError("Invalid frozen class order.")
expected_counts = {"train": 7855, "validation": 1686, "test": 1686}
if Counter(row["split"] for row in rows) != expected_counts:
    raise ValueError("Unexpected frozen partition sizes.")
for split in expected_counts:
    if {row["class_id"] for row in rows if row["split"] == split} != set(class_names):
        raise ValueError(f"Missing class in {split}.")
print(experiment_id, split_sha, expected_counts)
'''

IMAGES = '''if DATASET_ZIP:
    archive_path = Path(DATASET_ZIP)
    color_root = SCRATCH / "frozen-color"
    with zipfile.ZipFile(archive_path) as source:
        wanted = {row["path"] for row in rows}
        members = {}
        for member in source.namelist():
            parts = PurePosixPath(member).parts
            if len(parts) >= 2 and parts[-3:-2] == ("color",):
                relative = "/".join(parts[-2:])
                if relative in wanted:
                    if relative in members:
                        raise ValueError(f"Ambiguous dataset member: {relative}")
                    members[relative] = member
        if set(members) != wanted:
            raise ValueError("The dataset ZIP is missing selected original color images.")
        for relative, member in members.items():
            target = color_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read(member))
else:
    if DATASET_COLOR_ROOT:
        color_root = Path(DATASET_COLOR_ROOT)
    else:
        if importlib.util.find_spec("kagglehub") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
        import kagglehub
        downloaded = Path(kagglehub.dataset_download("abdallahalidev/plantvillage-dataset"))
        first = rows[0]["path"]
        candidates = [folder for folder in [downloaded, *downloaded.rglob("color")]
                      if (folder / first).is_file()]
        if len(candidates) != 1:
            raise ValueError("Could not identify one original color directory.")
        color_root = candidates[0]

def match_pixels(row):
    try:
        with Image.open(color_root / row["path"]) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            return digest == row["sha256_rgb"]
    except (OSError, ValueError):
        return False

with ThreadPoolExecutor(max_workers=8) as pool:
    mismatches = [row["path"] for row, matched in zip(rows, pool.map(match_pixels, rows)) if not matched]
if mismatches:
    raise ValueError(f"{len(mismatches)} selected images are missing or changed. "
                     f"Use the original Kaggle ZIP. First mismatch: {mismatches[0]}")
print(f"Verified all {len(rows):,} RGB hashes against the original split.")
'''


def build():
    notebook = json.loads((TRAINING / "plant_disease_training.ipynb").read_text(encoding="utf-8"))
    original = notebook["cells"]
    with ZipFile(BASELINE) as seed:
        split_hash = hashlib.sha256(seed.read("dataset/split_manifest.json")).hexdigest()
        config = seed.read("dataset/training_config.json")
        classes = seed.read("models/mobilenetv2/class_names.json")
        split = seed.read("dataset/split_manifest.json")
    baseline_hash = hashlib.sha256(BASELINE.read_bytes()).hexdigest()
    cells = []

    def add(kind, source):
        cell = {"cell_type": kind, "source": source.splitlines(keepends=True), "metadata": {}, "id": f"phase2-{len(cells)}"}
        if kind == "code":
            compile(source, cell["id"], "exec")
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    def prior(index):
        return "".join(original[index]["source"])

    add("markdown", "# AgroVision AI Phase 2\nTrain Custom CNN and ResNet50 on the frozen Phase 1 partitions. Upload the companion ZIP to /content and run sections 1–9 in a T4 GPU session.")
    add("markdown", "## 1. Configure the T4 runtime")
    setup = prior(2)
    start = setup.index("MODE =")
    end = setup.index("from collections")
    setup = setup[:start] + '''MODE = "QUICK"
PHASE2_ZIP = "/content/AgroVision_AI_Phase2_Colab.zip" # @param {type:"string"}
MOUNT_DRIVE = True # @param {type:"boolean"}
DATASET_ZIP = "" # @param {type:"string"}
DATASET_COLOR_ROOT = "" # @param {type:"string"}
ALLOW_CPU = False
RESUME = True

''' + setup[end:]
    add("code", setup)
    add("markdown", "## 2. Install the preserved baseline and frozen splits")
    add("code", f"EXPECTED_BASELINE = {baseline_hash!r}\nEXPECTED_SPLIT = {split_hash!r}\n" + SEED_BUNDLE)
    add("markdown", "## 3. Acquire and verify the exact source images")
    add("code", IMAGES)
    add("markdown", "## 4. Construct the datasets in frozen manifest order")
    stream = prior(8)
    start = stream.index("samples_dir =")
    end = stream.index("def decode_leaf")
    add("code", stream[:start] + stream[end:])
    add("markdown", "## 5. Define model architectures")
    add("code", prior(10))
    add("markdown", "## 6. Define training, held-out evaluation and cumulative export")
    original_split = prior(6)
    helpers = original_split[original_split.index("def json_bytes"):original_split.index("split_payload =")]
    utility = helpers + prior(12)
    new_paths = '''def paths_for(bundle_dir):
    files = [path for path in (bundle_dir / "dataset").rglob("*") if path.is_file()]
    required = {"model.keras", "metadata.json", "class_names.json", "metrics.json",
                "history.json", "confusion_matrix.json", "classification_report.json"}
    for model in MODEL_NAMES:
        folder = bundle_dir / "models" / model
        if all((folder / name).is_file() for name in required):
            files.extend(folder / name for name in required)
    return sorted(files)


'''
    utility = utility[:utility.index("def paths_for")] + new_paths + utility[utility.index("def export_zip"):]
    utility = (utility.replace("def export_zip():", "def export_zip(model_id):")
               .replace('f"{experiment_id}-agrovision.zip"', 'f"{experiment_id}-through-{model_id}.zip"')
               .replace("return export_zip()", "return export_zip(model_id)"))
    add("code", utility)
    add("markdown", "## 7. Train and export Custom CNN")
    add("code", 'cnn_bundle = train_and_export("custom_cnn")')
    add("markdown", "## 8. Train and export ResNet50")
    add("code", 'resnet_bundle = train_and_export("resnet50")')
    add("markdown", "## 9. Review shared-test metrics\nThe baseline trained on Windows CPU. The new models train on T4 with mixed precision when supported. Compare held-out scores across the shared test rows and benchmark every exported model locally on one CPU for latency comparisons.")
    add("code", prior(20))
    notebook["cells"] = cells
    path = TRAINING / NOTEBOOK
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with ZipFile(DELIVERY / "AgroVision_AI_Phase2_Colab.zip", "w", ZIP_DEFLATED) as kit:
        kit.write(path, NOTEBOOK)
        kit.write(BASELINE, "baseline.zip")
        kit.writestr("frozen/split_manifest.json", split)
        kit.writestr("frozen/class_names.json", classes)
        kit.writestr("frozen/training_config.json", config)
        kit.write(ROOT / "docs" / "PHASE2_COLAB.md", "PHASE2_COLAB.md")


if __name__ == "__main__":
    build()
