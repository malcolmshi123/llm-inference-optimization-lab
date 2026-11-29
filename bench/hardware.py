import csv
import json
import os
import subprocess

from server_config import GPU_TYPE


def expected_gpu_names():
    if GPU_TYPE == "A10":
        return ("NVIDIA A10", "NVIDIA A10G")
    return (f"NVIDIA {GPU_TYPE}",)


def gpu_identity():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = list(csv.reader(result.stdout.strip().splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 4:
        raise ValueError("Expected one GPU for the session")
    name, uuid, memory, driver = rows[0]
    if name not in expected_gpu_names():
        raise ValueError(
            f"Expected actual GPU {' or '.join(expected_gpu_names())}; observed {name}"
        )
    return {
        "name": name,
        "uuid": uuid,
        "memory_mib": int(memory),
        "driver_version": driver,
        "cloud_provider": os.environ.get("MODAL_CLOUD_PROVIDER"),
        "region": os.environ.get("MODAL_REGION"),
    }


def require_same_container(reference, observed):
    keys = (
        "name",
        "uuid",
        "memory_mib",
        "driver_version",
        "container_id",
        "cloud_provider",
        "region",
    )
    if any(
        not reference.get(key)
        or not observed.get(key)
        or reference[key] != observed[key]
        for key in keys
    ):
        raise ValueError("GPU/container session changed; do not combine these runs")


def runtime_gpu_identity(log):
    values = [
        line.partition("Runtime GPU identity: ")[2].strip()
        for line in log.splitlines()
        if "Runtime GPU identity: " in line
    ]
    if not values:
        return None
    return validate_gpu_identity(json.loads(values[-1]))


def validate_gpu_identity(identity):
    if (
        not isinstance(identity, dict)
        or any(
            not isinstance(identity.get(key), str) or not identity[key].strip()
            for key in ("name", "uuid", "driver_version")
        )
        or type(identity.get("memory_mib")) is not int
        or identity["memory_mib"] <= 0
    ):
        raise ValueError("Invalid runtime GPU identity in startup log")
    return identity


def validate_gpu_set(runs, expected_gpu=None):
    if len(runs) < 2:
        raise ValueError("GPU validation requires at least two runs")
    devices = []
    for run in runs:
        if run.get("kind") != "filing_bench" or run.get("status") != "completed":
            raise ValueError("GPU validation requires completed filing benchmarks")
        device = run.get("server", {}).get("runtime_gpu")
        if device is None:
            raise ValueError("Every run requires a verified GPU identity")
        devices.append(validate_gpu_identity(device))
    reference = devices[0]
    if expected_gpu and reference["name"] != expected_gpu:
        raise ValueError(
            f"Expected actual GPU {expected_gpu}; observed {reference['name']}"
        )
    if any(
        device[key] != reference[key]
        for device in devices[1:]
        for key in ("name", "memory_mib", "driver_version")
    ):
        raise ValueError("Observed GPU hardware or driver differs across the run set")
    return {
        "hardware_validation": "matched",
        "run_count": len(runs),
        "gpu": {
            key: reference[key] for key in ("name", "memory_mib", "driver_version")
        },
    }
