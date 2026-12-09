from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def code_digest():
    return object_digest({p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def read_records(path):
    with Path(path).open() as f:
        records = [json.loads(line) for line in f if line.strip()]
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)) or not records:
        raise ValueError(f"Empty manifest or duplicate image IDs: {path}")
    return records


def save_records(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record, allow_nan=False) + "\n")


def manifest_path(dataset, split):
    return Path("data/manifests") / f"{dataset}_{split}.jsonl"


def calibration_path(dataset):
    return Path("configs") / f"calibration_{dataset}.json"


def image_path(record):
    return Path("data/raw") / record["image"]


def command_output(argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=20, check=False)
        return (p.stdout if p.returncode == 0 else p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)


def environment():
    packages = {}
    for name in ["torch", "torchvision", "ultralytics", "numpy", "opencv-python"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "os": platform.platform(),
            "logical_cpus": os.cpu_count(), "packages": packages,
            "gpu": command_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv,noheader"]),
            "power_profile": command_output(["powerprofilesctl", "get"]),
            "git_commit": command_output(["git", "rev-parse", "HEAD"])}


def protocol(config, dataset):
    exports = read_json("models/exports.json")
    return {"dataset": dataset, "config": config, "exports": exports, "code_sha256": code_digest(),
            "runtime_validation_sha256": digest("models/validation_gpu.json"),
            "manifests": {s: digest(manifest_path(dataset, s)) for s in ["dev", "final"]}}


def verify_calibration(config, dataset):
    calibration = read_json(calibration_path(dataset))
    if calibration["protocol_sha256"] != object_digest(protocol(config, dataset)):
        raise RuntimeError("Study config, model exports or manifests changed after calibration. Recalibrate before final runs.")
    return calibration
