"""Check and provision the pinned Python dependencies for the Windows launcher."""

import importlib
import importlib.metadata as metadata
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys


REQUIREMENTS = Path(__file__).resolve().parents[1] / "backend" / "requirements.txt"
MODULES = ("fastapi", "uvicorn", "python_multipart", "pydantic", "numpy", "PIL", "tensorflow", "keras")


def mismatched_requirements():
    missing = []
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        pin = line.partition("#")[0].strip()
        if not pin:
            continue
        name, required = pin.split("==", 1)
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        if installed != required:
            missing.append(pin)
    return missing


def run_python(*args):
    return subprocess.run([sys.executable, *args], check=False).returncode


def main():
    if sys.version_info[:2] not in {(3, 11), (3, 12)} or struct.calcsize("P") != 8:
        print("AgroVision AI needs 64-bit Python 3.11 or 3.12.", file=sys.stderr)
        return 1

    missing = mismatched_requirements()
    if missing:
        print("Installing pinned backend dependencies. The first installation needs internet access.", flush=True)
        if importlib.util.find_spec("pip") is None:
            code = run_python("-m", "ensurepip", "--upgrade")
            if code:
                return code
        code = run_python("-m", "pip", "--disable-pip-version-check", "install", "-r", str(REQUIREMENTS))
        if code:
            print(f"pip install failed with exit code {code}.", file=sys.stderr)
            return code
        code = run_python("-m", "pip", "--disable-pip-version-check", "check")
        if code:
            return code
        importlib.invalidate_caches()
        remaining = mismatched_requirements()
        if remaining:
            print("Pinned dependencies could not be verified: " + ", ".join(remaining), file=sys.stderr)
            return 1

    try:
        for name in MODULES:
            importlib.import_module(name)
    except Exception as exc:
        print(f"Backend import failed for {name}: {exc}", file=sys.stderr)
        return 1
    print(f"Verified TensorFlow {metadata.version('tensorflow')} and Keras {metadata.version('keras')}.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
