import argparse
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import httpx

from bench.aiperf_client import (
    AIPERF_VERSION,
    CLIENT_PROTOCOL,
    benchmark_command,
    normalize_result,
    redact_artifacts,
    run_client,
    write_inputs,
)
from bench.batch_results import utc_now, write_json
from bench.cache_metrics import (
    cache_configuration,
    interval_summary,
    is_idle,
    parse_metrics,
    process_identity,
)
from bench.cache_workloads import manifest_digest
from bench.filing_analysis import (
    compare_runs,
    summarize_profiles,
    summarize_session,
    validate_interval,
)
from bench.hardware import expected_gpu_names, runtime_gpu_identity, validate_gpu_set
from server_config import (
    GPU_TYPE,
    MAX_MODEL_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    SERVER_SCALEDOWN_SECONDS,
    VLLM_VERSION,
    ServerConfig,
)

CLIENT_TIMEOUT_SECONDS = 180


def finalize_run(record, output, client, redact):
    try:
        redact_artifacts(output, redact)
    except (OSError, UnicodeError) as exc:
        record.update(status="failed", artifact_cleanup_error=redact(str(exc)))
    finally:
        if record["profile"]:
            try:
                response = client.post("/stop_profile")
                record["profile_cleanup_status"] = response.status_code
            except httpx.HTTPError as exc:
                record["profile_cleanup_error"] = redact(str(exc))
        record["ended_at"] = utc_now()
        write_json(output / "run.json", record)


def client_version():
    try:
        installed = version("aiperf")
    except PackageNotFoundError as exc:
        raise ValueError(
            "AIPerf was not found. Install requirements-benchmark.txt in your "
            "Windows or Linux environment; see docs/filing-workload.md."
        ) from exc
    if installed != AIPERF_VERSION:
        raise ValueError(f"External client must be AIPerf {AIPERF_VERSION}")
    return installed


def load_bundle(bundle):
    workload = json.loads((bundle / "workload.json").read_text(encoding="utf-8"))
    if (
        workload.get("kind") != "filing_workload"
        or workload.get("schema_version") != 1
        or workload.get("sha256") != manifest_digest(workload)
        or workload.get("model") != MODEL_NAME
        or workload.get("revision") != MODEL_REVISION
    ):
        raise ValueError("Invalid filing workload or digest")
    if workload.get("generation") != {
        "temperature": 0,
        "max_tokens": 128,
        "ignore_eos": False,
    }:
        raise ValueError("Unsupported filing generation controls")
    if any(
        type(r.get("prompt_tokens")) is not int
        or not 0 < r["prompt_tokens"] <= MAX_MODEL_LENGTH - 128
        or r.get("max_tokens") != 128
        for r in workload["requests"]
    ):
        raise ValueError("Invalid filing token limits")
    rows = [
        json.loads(line)
        for line in (bundle / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    expected = [
        {"prompt": r["prompt"], "output_tokens": r["max_tokens"]}
        for r in workload["requests"]
    ]
    if not rows or rows != expected:
        raise ValueError("External dataset differs from the saved workload")
    return workload


def run_benchmark(
    bundle,
    output,
    client,
    config,
    server_log,
    rate,
    concurrency,
    previous=None,
    expected_gpu=None,
    measurement_path="modal-web-server",
):
    if (
        not math.isfinite(rate)
        or rate <= 0
        or type(concurrency) is not int
        or not 1 <= concurrency <= 8
    ):
        raise ValueError("Use a finite positive request rate and concurrency 1-8")
    workload = load_bundle(bundle)
    log = server_log.read_text(encoding="utf-8")
    commands = [
        line.partition("Starting vLLM server with command: ")[2].strip()
        for line in log.splitlines()
        if "Starting vLLM server with command: " in line
    ]
    if not commands or not commands[-1]:
        raise ValueError(
            "Startup log is missing the startup command. Modal app logs defaults "
            "to the last 100 entries; fetch the full startup interval with "
            "--since 1d --source stdout, without --search."
        )
    if commands[-1] != " ".join(config.command()):
        raise ValueError(
            "Startup log does not match the requested server configuration"
        )
    device = runtime_gpu_identity(log)
    expected = (expected_gpu,) if expected_gpu else expected_gpu_names()
    if device is None or device["name"] not in expected:
        observed = device["name"] if device else "unverified"
        raise ValueError(
            f"Expected actual GPU {' or '.join(expected)}; observed {observed}"
        )
    output.mkdir(parents=True, exist_ok=False)
    record = {
        "kind": "filing_bench",
        "schema_version": 1,
        "status": "running",
        "started_at": utc_now(),
        "workload_sha256": workload["sha256"],
        "request_rate": rate,
        "concurrency": concurrency,
        "client_timeout_seconds": CLIENT_TIMEOUT_SECONDS,
        "measurement_path": measurement_path,
        "client_name": "aiperf",
        "client_protocol": CLIENT_PROTOCOL,
        "profile": config.profile_session is not None,
        "server": {
            "runtime_gpu": device,
            "prefix_caching": config.prefix_caching,
            "max_num_batched_tokens": config.max_num_batched_tokens,
            "gpu_declared": GPU_TYPE,
            "vllm_version_declared": VLLM_VERSION,
            "scaledown_window_seconds_declared": SERVER_SCALEDOWN_SECONDS,
            "startup_command": config.command(),
        },
        "metric_scope": "Entire CLI invocation, including its preflight and any internal preparation; not measured-request-only counters.",
    }
    write_json(output / "workload.json", workload)
    write_json(output / "run.json", record)

    def snapshot(name):
        response = client.get("/metrics", follow_redirects=True)
        response.raise_for_status()
        (output / f"{name}.prom").write_text(response.text, encoding="utf-8")
        samples = parse_metrics(response.text)
        cache_configuration(samples, config.prefix_caching)
        if not is_idle(samples):
            raise ValueError("Server must be idle at snapshot boundaries")
        return samples

    secrets = [
        os.environ.get(name, "") for name in ("MODAL_PROXY_KEY", "MODAL_PROXY_SECRET")
    ]

    def redact(value):
        for secret in sorted(filter(None, secrets), key=len, reverse=True):
            value = value.replace(secret, "[REDACTED]")
        return re.sub(r"(__modal_attempt_token=)[^\s'\"<>&]+", r"\1[REDACTED]", value)

    try:
        record["client_version"] = client_version()
        write_inputs(workload, output / "inputs.json")
        before = snapshot("before")
        validate_interval(before, before, 0)
        identity = process_identity(before)
        record["server"]["process_start_time_seconds"] = identity
        if previous and previous["server"]["process_start_time_seconds"] == identity:
            raise ValueError("A fresh server process is required")
        command = benchmark_command(
            bundle,
            output,
            len(workload["requests"]),
            rate,
            concurrency,
            record["profile"],
        )
        record["command"] = command
        write_json(output / "run.json", record)
        command = [*command, "--url", str(client.base_url).rstrip("/")]
        headers = [
            f"{key}:{value}"
            for key, value in zip(("Modal-Key", "Modal-Secret"), secrets)
            if value
        ]
        if headers:
            for header in headers:
                command.extend(["--header", header])
        try:
            result = run_client(
                command,
                text=True,
                encoding="utf-8",
                env={
                    **os.environ,
                    "PYTHONUTF8": "1",
                    "AIPERF_DATASET_MMAP_CACHE_DIR": str(output / "dataset-cache"),
                },
                timeout=CLIENT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            partial = "".join(
                part.decode("utf-8", errors="replace")
                if isinstance(part, bytes)
                else part or ""
                for part in (exc.stdout, exc.stderr)
            )
            (output / "client.log").write_text(redact(partial), encoding="utf-8")
            raise ValueError(
                "The external benchmark timed out; see client.log"
            ) from None
        (output / "client.log").write_text(
            redact(result.stdout + result.stderr), encoding="utf-8"
        )
        after = snapshot("after")
        record["invocation_metrics"] = interval_summary(before, after)
        if result.returncode:
            raise ValueError("The external benchmark failed; see client.log")
        raw = normalize_result(output / "aiperf", workload)
        write_json(output / "result.json", raw)
        record["result"] = raw
        if raw.get("completed") != len(workload["requests"]) or raw.get("failed", 0):
            raise ValueError(
                "External benchmark did not complete every selected request"
            )
        if raw.get("input_lens") != [r["prompt_tokens"] for r in workload["requests"]]:
            raise ValueError(
                "Server-reported input lengths or request order differ from the export"
            )
        record["verified_completions"] = validate_interval(
            before, after, len(workload["requests"])
        )
        record["status"] = "completed"
    except BaseException as exc:
        record.update(
            status="failed",
            error={"type": type(exc).__name__, "message": redact(str(exc))},
        )
        raise
    finally:
        finalize_run(record, output, client, redact)
    if record["status"] != "completed":
        raise ValueError("Benchmark cleanup failed; see run.json")
    return record


def main():
    parser = argparse.ArgumentParser(
        description="Run filing workloads with the external AIPerf CLI or compare a session pair."
    )
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run")
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--server-log", type=Path, required=True)
    run.add_argument("--request-rate", type=float, required=True)
    run.add_argument("--concurrency", type=int, choices=(1, 4, 8), required=True)
    run.add_argument("--prefix-caching", choices=("off", "on"), required=True)
    run.add_argument("--token-budget", type=int, choices=(2048, 4096), default=2048)
    run.add_argument("--profile-session")
    run.add_argument("--previous-run", type=Path)
    run.add_argument(
        "--expected-gpu", help="Require this exact observed GPU name before measurement"
    )
    compare = commands.add_parser("compare")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    compare.add_argument("--treatment", choices=("cache", "scheduling"), required=True)
    gpu_set = commands.add_parser("validate-set")
    gpu_set.add_argument("--runs", type=Path, nargs="+", required=True)
    gpu_set.add_argument("--expected-gpu")
    summarize = commands.add_parser("summarize")
    summarize.add_argument("--run-dir", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)
    profiles = commands.add_parser("profiles")
    profiles.add_argument("--run-dir", type=Path, required=True)
    profiles.add_argument("--output", type=Path, required=True)
    trace = commands.add_parser("trace")
    trace.add_argument("--input", type=Path, required=True)
    trace.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "compare":
        left, right = (
            json.loads(path.read_text(encoding="utf-8"))
            for path in (args.left, args.right)
        )
        print(json.dumps(compare_runs(left, right, args.treatment), indent=2))
    elif args.action == "validate-set":
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.runs]
        print(json.dumps(validate_gpu_set(runs, args.expected_gpu), indent=2))
    elif args.action in ("summarize", "profiles"):
        summary = (
            summarize_profiles if args.action == "profiles" else summarize_session
        )(args.run_dir)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
    elif args.action == "trace":
        from bench.profile_summary import summarize_trace

        opener = gzip.open if args.input.suffix == ".gz" else open
        with opener(args.input, "rt", encoding="utf-8") as stream:
            summary = summarize_trace(json.load(stream))
        if not summary["kernel_count"]:
            raise ValueError("Select a GPU worker trace containing kernel events")
        summary["trace_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
    else:
        names = ("VLLM_BASE_URL", "MODAL_PROXY_KEY", "MODAL_PROXY_SECRET")
        if any(not os.environ.get(name) for name in names):
            parser.error("Set VLLM_BASE_URL, MODAL_PROXY_KEY, and MODAL_PROXY_SECRET")
        config = ServerConfig(
            prefix_caching=args.prefix_caching == "on",
            max_num_batched_tokens=args.token_budget,
            profile_session=args.profile_session,
        )
        previous = (
            json.loads(args.previous_run.read_text(encoding="utf-8"))
            if args.previous_run
            else None
        )
        with httpx.Client(
            base_url=os.environ["VLLM_BASE_URL"].rstrip("/"),
            headers={
                "Modal-Key": os.environ["MODAL_PROXY_KEY"],
                "Modal-Secret": os.environ["MODAL_PROXY_SECRET"],
            },
            timeout=600,
        ) as client:
            run_benchmark(
                args.bundle.resolve(),
                args.output_dir.resolve(),
                client,
                config,
                args.server_log,
                args.request_rate,
                args.concurrency,
                previous,
                expected_gpu=args.expected_gpu,
            )


if __name__ == "__main__":
    main()
