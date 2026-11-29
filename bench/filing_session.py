import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from bench.aiperf_client import CLIENT_PROTOCOL
from bench.batch_results import utc_now, write_json
from bench.filing_analysis import compare_runs
from bench.filing_bench import client_version, load_bundle, run_benchmark
from bench.hardware import expected_gpu_names, require_same_container, validate_gpu_set
from server_config import ServerConfig


@dataclass(frozen=True)
class Condition:
    name: str
    round_name: str
    config: ServerConfig


def study_conditions(suite, profile_prefix):
    rows = [
        ("r1-off-long", "r1", False, 2048, None),
        ("r1-on-long", "r1", True, 2048, None),
        ("r2-on-long", "r2", True, 2048, None),
        ("r2-off-long", "r2", False, 2048, None),
    ]
    if suite == "all":
        rows += [
            ("r1-budget2048-long", "r1", False, 2048, None),
            ("r1-budget4096-long", "r1", False, 4096, None),
            ("r2-budget4096-long", "r2", False, 4096, None),
            ("r2-budget2048-long", "r2", False, 2048, None),
            ("profile-off", "r1", False, 2048, f"{profile_prefix}-off"),
            ("profile-on", "r1", True, 2048, f"{profile_prefix}-on"),
        ]
    elif suite != "cache":
        raise ValueError("Choose suite cache or all")
    return [
        Condition(name, round_name, ServerConfig(enabled, budget, profile))
        for name, round_name, enabled, budget, profile in rows
    ]


def health_probes(client, phase, destination):
    with destination.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        for sample in range(1, 4):
            started = time.monotonic()
            response = client.get("/health")
            response.raise_for_status()
            writer.writerow(
                [phase, sample, response.status_code, time.monotonic() - started]
            )


def run_session(instance, base, bundles, suite="cache"):
    base.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "running",
        "started_at": utc_now(),
        "measurement_path": "modal-asgi-loopback-v1",
        "suite": suite,
        "client_name": "aiperf",
        "client_protocol": CLIENT_PROTOCOL,
    }
    write_json(base / "session.json", record)
    try:
        for round_name in ("r1", "r2"):
            load_bundle(bundles[round_name])
        record["client_version"] = client_version()
        conditions = study_conditions(suite, base.name)
        runs = _run_conditions(instance, base, bundles, conditions)
        instance.finish.remote()
        if suite == "all":
            write_study_summary(base, runs)
        record["status"] = "completed"
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        record["ended_at"] = utc_now()
        write_json(base / "session.json", record)


def _run_conditions(instance, base, bundles, conditions):
    endpoint = instance.serve.get_web_url()
    if not endpoint:
        raise ValueError("Deploy modal_session_app.py before starting the session")
    reference = None
    runs = []
    with httpx.Client(
        base_url=endpoint,
        headers={
            "Modal-Key": os.environ["MODAL_PROXY_KEY"],
            "Modal-Secret": os.environ["MODAL_PROXY_SECRET"],
        },
        follow_redirects=True,
        timeout=120,
    ) as client:
        for condition in conditions:
            name, config = condition.name, condition.config
            print(f"Starting fresh vLLM process for {name}", flush=True)
            args = [config.prefix_caching, config.max_num_batched_tokens]
            if config.profile_session:
                args.append(config.profile_session)
            receipt = instance.configure.remote(*args)
            write_json(base / f"{name}-receipt.json", receipt)
            identity = receipt["runtime_gpu"]
            if identity["name"] not in expected_gpu_names():
                raise ValueError("Server GPU differs from the declared deployment type")
            reference = reference or identity
            require_same_container(reference, identity)
            startup = base / f"{name}-startup.txt"
            startup.write_text(
                "Runtime GPU identity: " + json.dumps(identity) + "\n"
                "Starting vLLM server with command: "
                + " ".join(receipt["startup_command"])
                + "\n",
                encoding="utf-8",
            )
            probes = base / f"{name}-health.csv"
            probes.write_text("phase,sample,http_status,total_s\n", encoding="utf-8")
            health_probes(client, "before", probes)
            record = run_benchmark(
                bundles[condition.round_name],
                base / name,
                client,
                config,
                startup,
                8,
                8,
                previous=runs[-1] if runs else None,
                expected_gpu=reference["name"],
                measurement_path="modal-asgi-loopback-v1",
            )
            health_probes(client, "after", probes)
            (base / name / "health-probes.csv").write_bytes(probes.read_bytes())
            runs.append(record)
            print(
                f"Completed {name}: {record['result']['completed']} requests",
                flush=True,
            )
    validation = validate_gpu_set(runs, reference["name"])
    validation.update(physical_gpu_validation="matched", container_validation="matched")
    write_json(base / "gpu-validation.json", validation)
    for round_name, left, right in (("r1", runs[0], runs[1]), ("r2", runs[3], runs[2])):
        write_json(
            base / f"{round_name}-comparison.json", compare_runs(left, right, "cache")
        )
    print(f"All {len(runs)} runs completed in the same GPU container", flush=True)
    return runs


def write_study_summary(base, runs):
    from bench.filing_analysis import summarize_session

    conditions = study_conditions("all", base.name)
    if len(runs) != len(conditions) or len(
        {run["server"]["process_start_time_seconds"] for run in runs}
    ) != len(runs):
        raise ValueError("The complete study requires ten distinct engine processes")
    by_name = {condition.name: run for condition, run in zip(conditions, runs)}
    scheduling = {}
    for round_name in ("r1", "r2"):
        left = by_name[f"{round_name}-budget2048-long"]
        right = by_name[f"{round_name}-budget4096-long"]
        comparison = compare_runs(left, right, "scheduling")
        comparison["identical_generated_texts"] = (
            left["result"]["generated_texts"] == right["result"]["generated_texts"]
        )
        scheduling[round_name] = comparison
    cache = summarize_session(base)
    write_json(base / "summary.json", cache)
    write_json(
        base / "study-summary.json",
        {
            "kind": "filing_study",
            "gpu_validation": validate_gpu_set(runs),
            "cache": cache,
            "scheduling": scheduling,
            "profiles": ["profile-off", "profile-on"],
            "interpretation": "Separate cache and scheduling pairs; profiling is diagnostic only. No cross-client or cross-GPU comparison.",
        },
    )


def main():
    import modal

    parser = argparse.ArgumentParser(
        description="Run filing experiments in one retained GPU container"
    )
    parser.add_argument("--suite", choices=("cache", "all"), default="cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bundle-r1", type=Path, required=True)
    parser.add_argument("--bundle-r2", type=Path, required=True)
    args = parser.parse_args()
    instance = modal.Cls.from_name(
        "llm-inference-optimization-lab", "ServingSession", environment_name="main"
    )()
    run_session(
        instance,
        args.output_dir,
        {"r1": args.bundle_r1, "r2": args.bundle_r2},
        args.suite,
    )


if __name__ == "__main__":
    main()
