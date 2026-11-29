import gzip
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

from bench.aiperf_client import normalize_result
from bench.cache_metrics import (
    cache_configuration,
    counter_changes,
    interval_summary,
    is_idle,
    parse_metrics,
    process_identity,
    series,
)
from bench.cache_workloads import manifest_digest
from bench.hardware import require_same_container, validate_gpu_set


def summarize_profiles(directory):
    from bench.profile_summary import summarize_trace

    directory = Path(directory)
    captures, runs = {}, []
    for suffix, enabled in (("off", False), ("on", True)):
        root = directory / f"profile-{suffix}"
        run, workload, result = (
            json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("run", "workload", "result")
        )
        if (
            run.get("status") != "completed"
            or not run.get("profile")
            or run["server"]["prefix_caching"] is not enabled
            or run["workload_sha256"] != manifest_digest(workload)
            or result != run["result"]
            or normalize_result(root / "aiperf", workload) != result
        ):
            raise ValueError("Profiling workload, configuration, or raw results differ")
        before, after = (
            parse_metrics((root / f"{phase}.prom").read_text(encoding="utf-8"))
            for phase in ("before", "after")
        )
        validate_interval(before, after, len(workload["requests"]))
        for snapshot in (before, after):
            cache_configuration(snapshot, enabled)
            if (
                not is_idle(snapshot)
                or process_identity(snapshot)
                != run["server"]["process_start_time_seconds"]
            ):
                raise ValueError(
                    "Profiling snapshots are not idle in the recorded process"
                )
        workers = []
        for path in (root / "traces").rglob("*"):
            if not path.is_file() or not (
                path.suffix == ".json" or path.name.endswith(".json.gz")
            ):
                continue
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8") as stream:
                summary = summarize_trace(json.load(stream))
            if summary["kernel_count"]:
                summary.update(
                    trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    file=path.relative_to(root).as_posix(),
                )
                workers.append(summary)
        if len(workers) != 1 or not workers[0]["annotations"]:
            raise ValueError("Expected one annotated GPU worker trace per profile")
        worker = workers[0]
        if (
            worker["device_properties"][0]["name"]
            != run["server"]["runtime_gpu"]["name"]
        ):
            raise ValueError("Trace GPU differs from observed runtime GPU")
        worker["context_tokens"] = sum(
            row["context_tokens"] for row in worker["annotations"]
        )
        if (
            worker["context_tokens"]
            != interval_summary(before, after)["new_prefill_tokens"]
        ):
            raise ValueError("Trace context tokens and prefill counters differ")
        captures[suffix] = {
            key: worker[key]
            for key in (
                "summed_kernel_ms",
                "kernel_union_ms",
                "kernel_span_ms",
                "kernel_count",
                "context_tokens",
                "trace_sha256",
                "file",
            )
        }
        runs.append(run)
    validate_gpu_set(runs)
    require_same_container(
        runs[0]["server"]["runtime_gpu"], runs[1]["server"]["runtime_gpu"]
    )
    for key in (
        "workload_sha256",
        "client_name",
        "client_version",
        "client_protocol",
        "request_rate",
        "concurrency",
        "measurement_path",
    ):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Profiling controls differ: {key}")
    for key in (
        "max_num_batched_tokens",
        "gpu_declared",
        "vllm_version_declared",
        "scaledown_window_seconds_declared",
    ):
        if runs[0]["server"][key] != runs[1]["server"][key]:
            raise ValueError(f"Profiling server controls differ: {key}")
    if (
        runs[0]["server"]["process_start_time_seconds"]
        == runs[1]["server"]["process_start_time_seconds"]
    ):
        raise ValueError("Profiling requires fresh engine processes")
    off, on = captures["off"], captures["on"]
    return {
        "kind": "filing_profile_diagnostic",
        "captures": captures,
        "summed_kernel_change_pct": 100
        * (on["summed_kernel_ms"] / off["summed_kernel_ms"] - 1),
        "identical_generated_texts": runs[0]["result"]["generated_texts"]
        == runs[1]["result"]["generated_texts"],
        "interpretation": "Single profiled diagnostic pair; kernel sums are not utilization, isolated prefill GPU time, or unprofiled speedup.",
    }


def validate_interval(before, after, expected):
    name = "vllm:request_success_total"
    initial = series(before, name)
    if not initial or any(initial.values()):
        raise ValueError("A fresh server with zero prior completions is required")
    changes = counter_changes(before, after, name)
    if changes is None or any(value % 1 for value in changes.values()):
        raise ValueError("Integer completed-request counters are required")
    if any(
        value and dict(labels).get("finished_reason") not in ("stop", "length")
        for labels, value in changes.items()
    ):
        raise ValueError("Server recorded unsuccessful completions")
    completed = sum(changes.values())
    if completed != expected:
        raise ValueError("Server completions do not match timed requests")
    return int(completed)


def compare_runs(left, right, treatment):
    if treatment not in ("cache", "scheduling"):
        raise ValueError("Unknown comparison treatment")
    for run in (left, right):
        if (
            run.get("kind") != "filing_bench"
            or run.get("status") != "completed"
            or run.get("profile")
        ):
            raise ValueError(
                "Comparison requires completed, unprofiled filing benchmarks"
            )
    if left.get("client_name", "vllm") != right.get("client_name", "vllm") or left.get(
        "client_protocol", "vllm-bench-serve-v1"
    ) != right.get("client_protocol", "vllm-bench-serve-v1"):
        raise ValueError("Comparison controls differ: client protocol")
    for key in ("workload_sha256", "request_rate", "concurrency", "client_version"):
        if left[key] != right[key]:
            raise ValueError(f"Comparison controls differ: {key}")
    if left.get("client_timeout_seconds") != right.get("client_timeout_seconds"):
        raise ValueError("Comparison controls differ: client timeout")
    if left.get("measurement_path") != right.get("measurement_path"):
        raise ValueError("Comparison controls differ: measurement path")
    if (
        left["server"]["process_start_time_seconds"]
        == right["server"]["process_start_time_seconds"]
    ):
        raise ValueError("Comparison requires fresh server processes")
    for key in (
        "gpu_declared",
        "vllm_version_declared",
        "scaledown_window_seconds_declared",
    ):
        if left["server"].get(key) != right["server"].get(key):
            raise ValueError(f"Server controls differ: {key}")
    hardware_validation = validate_gpu_set([left, right])["hardware_validation"]
    devices = [run["server"]["runtime_gpu"] for run in (left, right)]
    if any(device.get("container_id") for device in devices):
        require_same_container(*devices)
    axis = "prefix_caching" if treatment == "cache" else "max_num_batched_tokens"
    fixed = "max_num_batched_tokens" if treatment == "cache" else "prefix_caching"
    if (
        left["server"][fixed] != right["server"][fixed]
        or left["server"][axis] == right["server"][axis]
    ):
        raise ValueError("Change exactly the selected treatment")
    changes = {}
    for key in (
        "median_ttft_ms",
        "median_e2el_ms",
        "output_throughput",
        "request_throughput",
    ):
        a, b = left["result"][key], right["result"][key]
        if (
            type(a) not in (int, float)
            or type(b) not in (int, float)
            or not math.isfinite(a)
            or not math.isfinite(b)
            or a <= 0
            or b < 0
        ):
            raise ValueError(f"Invalid metric {key}")
        changes[key] = 100 * (b / a - 1)
    return {
        "treatment": treatment,
        "hardware_validation": hardware_validation,
        "changes_pct": changes,
        "interpretation": (
            "Right relative to left. Negative latency is faster; positive throughput is higher. "
            "One session pair does not establish statistical significance. "
            "Observed GPU model, memory, and driver match."
        ),
    }


def summarize_session(directory):
    directory = Path(directory)
    runs, rows, processes = [], [], []
    previous_end = None
    client_replays = []
    for name, enabled in (
        ("r1-off-long", False),
        ("r1-on-long", True),
        ("r2-on-long", True),
        ("r2-off-long", False),
    ):
        root = directory / name
        saved = {
            filename: json.loads(
                (root / f"{filename}.json").read_text(encoding="utf-8")
            )
            for filename in ("run", "workload", "result")
        }
        run, workload, result = (saved[key] for key in ("run", "workload", "result"))
        expected = len(workload["requests"])
        if run.get("client_name") == "aiperf":
            client_replays.append((root, workload, result))
        if (
            workload["sha256"] != manifest_digest(workload)
            or run["workload_sha256"] != workload["sha256"]
            or result != run["result"]
            or result.get("completed") != expected
            or result.get("failed", 0)
            or any(result.get("errors", []))
            or result["input_lens"]
            != [request["prompt_tokens"] for request in workload["requests"]]
        ):
            raise ValueError(f"Saved workload or client results differ: {name}")
        before, after = (
            parse_metrics((root / f"{phase}.prom").read_text(encoding="utf-8"))
            for phase in ("before", "after")
        )
        for snapshot in (before, after):
            cache_configuration(snapshot, run["server"]["prefix_caching"])
            if not is_idle(snapshot):
                raise ValueError(
                    f"Server was not idle at the snapshot boundary: {name}"
                )
        if run["server"]["prefix_caching"] is not enabled:
            raise ValueError(
                f"Folder treatment disagrees with recorded configuration: {name}"
            )
        started = datetime.fromisoformat(run["started_at"])
        ended = datetime.fromisoformat(run["ended_at"])
        if ended < started or (previous_end is not None and started < previous_end):
            raise ValueError(
                f"Execution order does not match the sequential study: {name}"
            )
        previous_end = ended
        completed = validate_interval(before, after, expected)
        metrics = interval_summary(before, after)
        identity = process_identity(before)
        if identity != run["server"]["process_start_time_seconds"]:
            raise ValueError(f"Saved process identity differs: {name}")
        processes.append(identity)
        server_means = {}
        for metric, field in (
            ("vllm:time_to_first_token_seconds", "server_mean_ttft_ms"),
            ("vllm:e2e_request_latency_seconds", "server_mean_e2el_ms"),
        ):
            counts = counter_changes(before, after, metric + "_count")
            totals = counter_changes(before, after, metric + "_sum")
            if counts is None or totals is None or sum(counts.values()) != expected:
                raise ValueError(f"Latency histogram counts differ: {name}")
            server_means[field] = 1000 * sum(totals.values()) / expected
        rows.append(
            {
                "run": name,
                "completed": completed,
                "output_tokens": result["total_output_tokens"],
                "runtime_gpu": run["server"]["runtime_gpu"],
                "invocation_metrics": metrics,
                **{
                    key: result[key]
                    for key in ("median_ttft_ms", "median_e2el_ms", "output_throughput")
                },
                **server_means,
                "mean_client_server_e2el_gap_ms": result["mean_e2el_ms"]
                - server_means["server_mean_e2el_ms"],
            }
        )
        runs.append(run)
    if len(set(processes)) != 4:
        raise ValueError("Each condition requires a distinct engine process")
    clients = {
        (
            run.get("client_name", "vllm"),
            run["client_version"],
            run.get("client_protocol", "vllm-bench-serve-v1"),
        )
        for run in runs
    }
    if len(clients) != 1:
        raise ValueError(
            "All four conditions require the same client protocol and version"
        )
    for root, workload, result in client_replays:
        if normalize_result(root / "aiperf", workload) != result:
            raise ValueError(
                f"Raw AIPerf exports differ from saved client results: {root.name}"
            )
    hardware = validate_gpu_set(runs)
    for run in runs:
        require_same_container(
            runs[0]["server"]["runtime_gpu"], run["server"]["runtime_gpu"]
        )
    comparisons = {}
    for name, left, right in (("r1", runs[0], runs[1]), ("r2", runs[3], runs[2])):
        comparisons[name] = compare_runs(left, right, "cache")
        comparisons[name]["identical_generated_texts"] = (
            left["result"]["generated_texts"] == right["result"]["generated_texts"]
        )
    return {
        "kind": "filing_session_report",
        "client_name": runs[0].get("client_name", "vllm"),
        "client_version": runs[0]["client_version"],
        "client_protocol": runs[0].get("client_protocol", "vllm-bench-serve-v1"),
        "gpu_validation": hardware,
        "physical_gpu_validation": "matched",
        "container_validation": "matched",
        "runs": rows,
        "comparisons": comparisons,
        "interpretation": "Two pairs of curated filing questions under simulated load. Client timings include transport; server means are supplementary. Output equality does not establish answer quality. Profiled runs are excluded.",
    }
