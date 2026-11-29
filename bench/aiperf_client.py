import json
import math
import statistics
import subprocess
import sys

from server_config import MODEL_NAME

AIPERF_VERSION = "0.14.0"
CLIENT_PROTOCOL = "aiperf-inputs-json-v1"


def run_client(command, *, timeout, **kwargs):
    import psutil

    with psutil.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except BaseException as exc:
            try:
                children = process.children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            for child in reversed(children):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
            stdout, stderr = process.communicate()
            psutil.wait_procs(children, timeout=5)
            if isinstance(exc, subprocess.TimeoutExpired):
                raise subprocess.TimeoutExpired(
                    command, timeout, output=stdout, stderr=stderr
                ) from None
            raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def redact_artifacts(directory, redact):
    for artifact in directory.rglob("*"):
        if artifact.is_file() and artifact.suffix in {
            ".json",
            ".jsonl",
            ".log",
            ".csv",
            ".txt",
            ".yaml",
            ".yml",
        }:
            original = artifact.read_text(encoding="utf-8", errors="replace")
            cleaned = redact(original)
            if cleaned != original:
                artifact.write_text(cleaned, encoding="utf-8")


def request_payload(request):
    return {
        "model": MODEL_NAME,
        "prompt": request["prompt"],
        "temperature": 0,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def write_inputs(workload, path):
    inputs = {
        "data": [
            {
                "session_id": str(index),
                "payloads": [request_payload(request)],
            }
            for index, request in enumerate(workload["requests"])
        ]
    }
    path.write_text(json.dumps(inputs, ensure_ascii=False) + "\n", encoding="utf-8")
    return inputs


def benchmark_command(bundle, output, count, rate, concurrency, profile):
    command = [sys.executable, "-m", "aiperf", "profile", "--model", MODEL_NAME]
    for flag, value in (
        ("--endpoint-type", "completions"),
        ("--input-file", output / "inputs.json"),
        ("--custom-dataset-type", "inputs_json"),
        ("--dataset-sampling-strategy", "sequential"),
        ("--tokenizer", bundle / "tokenizer"),
        ("--request-count", count),
        ("--request-rate", rate),
        ("--concurrency", concurrency),
        ("--arrival-pattern", "poisson"),
        ("--random-seed", 42),
        ("--wait-for-model-timeout", 0),
        ("--request-timeout-seconds", 120),
        ("--workers-max", 1),
        ("--ui", "none"),
        ("--export-level", "raw"),
        ("--output-artifact-dir", output / "aiperf"),
    ):
        command.extend((flag, str(value)))
    command.extend(
        (
            "--streaming",
            "--use-server-token-count",
            "--no-server-metrics",
            "--no-gpu-telemetry",
            "--no-auto-plot",
            "--no-export-outputs-json",
        )
    )
    if profile:
        command.append("--server-profiler")
    return command


def metric(values, key, unit, field="value"):
    entry = values[key]
    value = entry[field]
    if (
        entry["unit"] != unit
        or type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"Invalid AIPerf metric {key}")
    return value


def normalize_result(directory, workload):
    summary = json.loads(
        (directory / "profile_export_aiperf.json").read_text(encoding="utf-8")
    )
    expected = len(workload["requests"])
    if (
        summary.get("aiperf_version") != AIPERF_VERSION
        or summary.get("is_complete") is not True
        or summary.get("was_cancelled")
        or summary.get("error_summary")
        or summary.get("warmup_metrics")
        or summary.get("runtime_submission_invalid_reasons")
        or summary["request_count"]["avg"] != expected
    ):
        raise ValueError("AIPerf run is incomplete, failed, or includes warmup")
    records = []
    for filename in ("profile_export.jsonl", "profile_export_raw.jsonl"):
        rows = [
            json.loads(line)
            for line in (directory / filename).read_text(encoding="utf-8").splitlines()
        ]
        if len(rows) != expected:
            raise ValueError("AIPerf request count differs from workload")
        rows.sort(key=lambda row: row["metadata"]["session_num"])
        for index, row in enumerate(rows):
            meta = row["metadata"]
            if (
                meta["session_num"] != index
                or meta["conversation_id"] != str(index)
                or meta["benchmark_phase"] != "profiling"
                or row.get("error")
                or meta.get("was_cancelled")
                or meta.get("context_overflow_skip")
            ):
                raise ValueError("AIPerf request identity, phase, or success differs")
        records.append(rows)
    measured, raw = records
    ttfts, latencies, lengths, outputs, texts = [], [], [], [], []
    previous_start = None
    for row, response, request in zip(measured, raw, workload["requests"]):
        start = row["metadata"]["request_start_ns"]
        if (previous_start is not None and start < previous_start) or response[
            "metadata"
        ] != row["metadata"]:
            raise ValueError("AIPerf request dispatch order or metadata differs")
        previous_start = start
        if response["status"] != 200 or response["payload"] != request_payload(request):
            raise ValueError("AIPerf HTTP status or exact payload differs")
        chunks, done = [], False
        for event in response["responses"]:
            for packet in event["packets"]:
                if packet["name"] == "data":
                    if packet["value"] == "[DONE]":
                        done = True
                    else:
                        chunks.append(json.loads(packet["value"]))
        choices = [choice for chunk in chunks for choice in chunk.get("choices", [])]
        usage = next(
            (chunk["usage"] for chunk in reversed(chunks) if chunk.get("usage")), {}
        )
        metrics = row["metrics"]
        length = metric(metrics, "input_sequence_length", "tokens")
        output = metric(metrics, "output_sequence_length", "tokens")
        if (
            not done
            or not choices
            or choices[-1].get("finish_reason") not in ("stop", "length")
            or length != request["prompt_tokens"]
            or usage.get("prompt_tokens") != length
            or usage.get("completion_tokens") != output
            or output % 1
            or not 0 < output <= 128
        ):
            raise ValueError("AIPerf completion or server token usage differs")
        ttft = metric(metrics, "time_to_first_token", "ms")
        ttfts.append(ttft)
        latencies.append(ttft + metric(metrics, "full_decode_duration", "ms"))
        lengths.append(int(length))
        outputs.append(int(output))
        texts.append("".join(choice.get("text", "") for choice in choices))
    return {
        "completed": expected,
        "failed": 0,
        "errors": [""] * expected,
        "input_lens": lengths,
        "output_lens": outputs,
        "generated_texts": texts,
        "total_output_tokens": sum(outputs),
        "median_ttft_ms": statistics.median(ttfts),
        "mean_ttft_ms": statistics.mean(ttfts),
        "median_e2el_ms": statistics.median(latencies),
        "mean_e2el_ms": statistics.mean(latencies),
        "output_throughput": metric(
            summary, "output_token_throughput", "tokens/sec", "avg"
        ),
        "request_throughput": metric(
            summary, "request_throughput", "requests/sec", "avg"
        ),
        "metric_definitions": {
            "e2el": "AIPerf time_to_first_token + full_decode_duration; full response completion",
            "throughput": "AIPerf aggregate throughput over its observation window",
        },
    }
