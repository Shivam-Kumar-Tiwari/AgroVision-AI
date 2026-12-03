"""Verify a clean packaged Windows launch and an index-disabled one-click restart."""
import argparse
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

FULL = "full-63a0a0dd0ce760a2"
QUICK = "quick-57dd22e00b33561e"


def get_json(url, **kwargs):
    with urlopen(Request(url, **kwargs), timeout=90) as response:
        return json.load(response)


def verify_inference(address, root):
    inventory = get_json(address + "/api/experiments")
    assert inventory["default_id"] == FULL
    assert {row["id"] for row in inventory["experiments"]} == {QUICK, FULL}
    for experiment in inventory["experiments"]:
        assert experiment["installed_models"] == 3
        experiment_id = experiment["id"]
        query = "?experiment_id=" + quote(experiment_id)
        dataset = get_json(address + "/api/dataset" + query)
        expected = 54284 if experiment_id == FULL else 11227
        assert dataset["experiment"]["selected_images"] == expected
        sample = next(row for row in dataset["samples"] if row["class_id"] == "Tomato___Early_blight")
        with urlopen(address + "/api/samples/" + quote(sample["filename"]) + query, timeout=20) as response:
            image = response.read()
        for model in get_json(address + "/api/models" + query):
            boundary = "agrovision-release-qa"
            header = ""
            for name, value in (("experiment_id", experiment_id), ("model_id", model["id"])):
                header += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            header += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="leaf.jpg"\r\n'
                       'Content-Type: image/jpeg\r\n\r\n')
            result = get_json(address + "/api/predict",
                              data=header.encode() + image + f"\r\n--{boundary}--\r\n".encode(),
                              headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            assert result["experiment_id"] == experiment_id and result["model_id"] == model["id"]
            assert result["inference_ms"] > 0 and len(result["top_predictions"]) == 3
            print(f"{experiment['mode']} {model['name']} | {result['prediction']['class_id']}", flush=True)
    python = root / ".venv/Scripts/python.exe"
    for experiment_id in (QUICK, FULL):
        subprocess.run([str(python), "-m", "backend.app.import_bundle", "--select", experiment_id],
                       cwd=root, check=True)
        assert get_json(address + "/api/health")["experiment_id"] == experiment_id


def run_launcher(root, log, *, offline):
    options = os.environ.copy()
    options.pop("AGROVISION_ARTIFACTS_DIR", None)
    options.update(TF_CPP_MIN_LOG_LEVEL="3", TF_NUM_INTRAOP_THREADS="4", TF_NUM_INTEROP_THREADS="2")
    system = Path(os.environ["SystemRoot"])
    with socket.socket() as conflict:
        if offline:
            options.update(PIP_NO_INDEX="1", PIP_CONFIG_FILE=os.devnull, PIP_FIND_LINKS="")
            command = [str(system / "System32/cmd.exe"), "/d", "/c", "Start_AgroVision.cmd"]
        else:
            conflict.bind(("127.0.0.1", 0))
            conflict.listen()
            port = conflict.getsockname()[1]
            assert 1024 <= port <= 65525
            command = [str(system / "System32/WindowsPowerShell/v1.0/powershell.exe"), "-NoProfile",
                       "-ExecutionPolicy", "Bypass", "-File", str(root / "scripts/start.ps1"),
                       "-Bootstrap", "-Port", str(port)]
        with log.open("wb") as output:
            proc = subprocess.Popen(command, cwd=root, env=options, stdin=subprocess.DEVNULL,
                                    stdout=output, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                if not offline:
                    print("PowerShell 5.1 clean dependency installation started.", flush=True)
                until = time.monotonic() + (75 if offline else 420)
                address = None
                while time.monotonic() < until:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Launcher exited {proc.returncode}.")
                    message = log.read_text(encoding="utf-8", errors="replace")
                    match = re.search(r"AgroVision AI\s+(http://127\.0\.0\.1:\d+)/", message)
                    if match:
                        try:
                            health = get_json(match[1] + "/api/health")
                            if health["experiment_id"] == FULL and health["installed_models"] == 3:
                                address = match[1]
                                break
                        except OSError:
                            pass
                    time.sleep(0.5)
                if address is None:
                    raise TimeoutError("The extracted server did not become reachable.")
                assert "Verified TensorFlow 2.20.0 and Keras 3.13.2." in message
                assert "NativeCommandError" not in message
                assert ("Installing pinned backend dependencies." in message) != offline
                if not offline:
                    assert f"Port {port} is occupied." in message and not address.endswith(f":{port}")
                with urlopen(address + "/", timeout=15) as response:
                    assert response.status == 200 and b"/assets/" in response.read()
                if offline:
                    verify_inference(address, root)
                    if options.get("AGROVISION_PLAYWRIGHT") and options.get("AGROVISION_NODE"):
                        options["AGROVISION_QA_URL"] = address
                        options["AGROVISION_QA_OUTPUT"] = str(log.parent / "packaged-browser")
                        subprocess.run([options["AGROVISION_NODE"], str(root / "scripts/capture_demo.cjs")],
                                       cwd=root, env=options, check=True)
                print(f"{'One-click restart with pip disabled' if offline else 'PowerShell 5.1 first launch'} verified.", flush=True)
            except BaseException:
                print(log.read_text(encoding="utf-8", errors="replace")[-2800:], flush=True)
                raise
            finally:
                if proc.poll() is None:
                    subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
                    proc.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.mkdir(parents=True)
    with ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        for name in names:
            parts = PurePosixPath(name).parts
            assert parts[0] == "AgroVision-AI" and ".." not in parts and "\\" not in name and ":" not in name
            assert not {"node_modules", ".venv", ".cache", ".kaggle", ".env"}.intersection(parts)
        assert sum(name.endswith("/model.keras") for name in names) == 6
        assert archive.testzip() is None
        archive.extractall(destination)
    root = destination / "AgroVision-AI"
    assert not (root / ".venv").exists()
    run_launcher(root, destination / "first-startup.log", offline=False)
    run_launcher(root, destination / "offline-restart.log", offline=True)


if __name__ == "__main__":
    main()
