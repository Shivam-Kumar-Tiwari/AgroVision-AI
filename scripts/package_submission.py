"""Build a self-contained source and model submission ZIP."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DELIVERY = ROOT / "deliverables"
sys.path.insert(0, str(ROOT))

from backend.app.services.artifacts import BASELINE_BACKUP, cpu_benchmark_path, experiment_bundles, model_metadata, read_json


def main():
    student = json.loads((ROOT / "data" / "student_info.json").read_bytes())
    student_name = "_".join(student["name"].split())
    artifacts = ROOT / "artifacts"
    bundle, installed = experiment_bundles(artifacts)
    release = any(metadata["mode"] == "FULL" for _, metadata in installed.values())
    if release:
        active = read_json(bundle / "dataset/dataset_metadata.json")
        if active["mode"] != "FULL" or {metadata["mode"] for _, metadata in installed.values()} != {"FULL", "QUICK"}:
            raise ValueError("The FULL submission requires both installed snapshots and the verified FULL default.")
    suffix = "_FULL_Final.zip" if release else "_Final.zip"
    target = DELIVERY / f"AgroVision_AI_{student_name}_{student['roll_number']}{suffix}"
    staged = target.with_suffix(".tmp")
    models = ("mobilenetv2", "custom_cnn", "resnet50")
    files = [ROOT / name for name in ("README.md", "Start_AgroVision.cmd", "AGENTS.md", "PLAN.md", "TASKS.md", ".env.example", ".gitignore")]
    excluded = {"node_modules", "__pycache__", ".pytest_cache", ".cache", ".venv", ".git",
                ".env", ".kaggle", "kaggle.json", ".npmrc"}
    for folder in ("backend", "data", "docs", "frontend", "scripts", "training"):
        files.extend(path for path in (ROOT / folder).rglob("*") if path.is_file()
                     and not excluded.intersection(path.relative_to(ROOT).parts)
                     and not path.name.startswith(".env.")
                     and path.suffix.lower() not in {".pem", ".key"})
    files.extend([artifacts / "active.json", artifacts / "README.md"])
    if release:
        files.append(artifacts / "experiments.json")
    manifests = {}
    for folder in ([path for path, _ in installed.values()] if release else [bundle]):
        manifest_path = folder / "manifest.json"
        manifest = read_json(manifest_path)
        files.append(manifest_path)
        for name, checksum in manifest["files"].items():
            source = folder / name
            manifests[source.relative_to(ROOT).as_posix()] = checksum
            files.append(source)
        for model in models:
            spec = model_metadata(folder, model)
            if spec is None:
                raise ValueError(f"{folder.name} lacks the evaluated {model} model.")
            metadata, _ = spec
            historical = cpu_benchmark_path(artifacts, metadata)
            if historical.is_file():
                files.append(historical)
            if release:
                files.append(cpu_benchmark_path(artifacts, metadata, "release-v1"))
    files.append(BASELINE_BACKUP)
    files.extend(DELIVERY / name for name in ("AgroVision_AI_Report.docx", "AgroVision_AI_Report.pdf",
                 "AgroVision_AI_Presentation.pptx", "AgroVision_AI_Phase2_Colab.zip",
                 "AgroVision_AI_MobileNetV2_Quick.zip", "AgroVision_AI_Phase3_Colab.zip"))
    if release:
        files.extend(DELIVERY / name for name in ("AgroVision_AI_Phase4_Full_Colab.zip",
                     "AgroVision_AI_Viva_Preparation.docx", "AgroVision_AI_Quick_Revision.pdf"))
    with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(set(files)):
            archive.write(path, (Path("AgroVision-AI") / path.relative_to(ROOT)).as_posix(),
                          compress_type=zipfile.ZIP_STORED if path.suffix == ".zip" else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(staged) as archive:
        if archive.testzip() is not None:
            raise ValueError("Submission ZIP failed its integrity check.")
        for member, expected in manifests.items():
            with archive.open("AgroVision-AI/" + member) as packed:
                if hashlib.file_digest(packed, "sha256").hexdigest() != expected:
                    raise ValueError(f"Packaged artifact differs for {member}.")
    staged.replace(target)
    print(f"{target} | {target.stat().st_size:,} bytes | {len(set(files))} files | {len(manifests)} verified artifact hashes")


if __name__ == "__main__":
    main()
