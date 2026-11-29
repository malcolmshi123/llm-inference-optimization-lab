import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from bench.aiperf_client import (
    benchmark_command,
    normalize_result,
    run_client,
    write_inputs,
)


class AIPerfClientTests(unittest.TestCase):
    def test_interrupt_stops_child_services_before_propagating(self):
        process = MagicMock()
        process.__enter__.return_value = process
        process.communicate.side_effect = [KeyboardInterrupt(), ("partial", "")]
        child = MagicMock()
        process.children.return_value = [child]
        psutil = MagicMock(NoSuchProcess=ProcessLookupError)
        psutil.Popen.return_value = process
        with (
            patch.dict("sys.modules", {"psutil": psutil}),
            self.assertRaises(KeyboardInterrupt),
        ):
            run_client(["client"], timeout=1)
        child.kill.assert_called_once()
        process.kill.assert_called_once()

    def workload(self):
        return {
            "requests": [
                {"prompt": "exact prompt", "prompt_tokens": 2, "max_tokens": 128}
            ]
        }

    def exports(self, root):
        summary = {
            "aiperf_version": "0.14.0",
            "is_complete": True,
            "was_cancelled": False,
            "error_summary": [],
            "request_count": {"avg": 1},
            "request_throughput": {"unit": "requests/sec", "avg": 2},
            "output_token_throughput": {"unit": "tokens/sec", "avg": 2},
        }
        meta = {
            "session_num": 0,
            "conversation_id": "0",
            "benchmark_phase": "profiling",
            "request_start_ns": 100,
            "request_end_ns": 200,
        }
        metrics = {
            name: {"value": value, "unit": unit}
            for name, value, unit in (
                ("time_to_first_token", 10, "ms"),
                ("full_decode_duration", 20, "ms"),
                ("input_sequence_length", 2, "tokens"),
                ("output_sequence_length", 1, "tokens"),
            )
        }
        record = {"metadata": meta, "metrics": metrics}
        payload = write_inputs(self.workload(), root / "inputs.json")["data"][0][
            "payloads"
        ][0]
        raw = {
            "metadata": meta,
            "status": 200,
            "payload": payload,
            "responses": [
                {
                    "packets": [
                        {
                            "name": "data",
                            "value": json.dumps(
                                {
                                    "choices": [
                                        {"text": "answer", "finish_reason": "stop"}
                                    ],
                                    "usage": {
                                        "prompt_tokens": 2,
                                        "completion_tokens": 1,
                                    },
                                }
                            ),
                        }
                    ]
                },
                {"packets": [{"name": "data", "value": "[DONE]"}]},
            ],
        }
        for name, value in (
            ("profile_export_aiperf.json", summary),
            ("profile_export.jsonl", record),
            ("profile_export_raw.jsonl", raw),
        ):
            (root / name).write_text(json.dumps(value) + "\n", encoding="utf-8")
        return record, raw

    def test_command_uses_exact_replay_and_explicit_load_without_warmup(self):
        command = benchmark_command(Path("bundle"), Path("out"), 6, 2, 8, False)
        self.assertEqual(command[2:5], ["aiperf", "profile", "--model"])
        for flag, expected in (
            ("--custom-dataset-type", "inputs_json"),
            ("--dataset-sampling-strategy", "sequential"),
            ("--request-count", "6"),
            ("--request-rate", "2"),
            ("--concurrency", "8"),
            ("--wait-for-model-timeout", "0"),
        ):
            self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertNotIn("--warmup-request-count", command)
        self.assertNotIn("--server-profiler", command)
        self.assertIn(
            "--server-profiler", benchmark_command(Path("b"), Path("o"), 1, 1, 1, True)
        )

    def test_normalized_latency_includes_full_response_and_preserves_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.exports(root)
            result = normalize_result(root, self.workload())
            self.assertEqual(result["median_e2el_ms"], 30)
            self.assertEqual(result["median_ttft_ms"], 10)
            self.assertEqual(result["generated_texts"], ["answer"])
            self.assertEqual(result["input_lens"], [2])
            self.assertEqual(result["total_output_tokens"], 1)

    def test_rejects_failed_missing_duplicated_or_changed_requests(self):
        for mutation in (
            "prompt",
            "usage",
            "duplicate",
            "missing_done",
            "error",
            "nan",
            "units",
            "phase",
        ):
            with self.subTest(mutation=mutation), TemporaryDirectory() as directory:
                root = Path(directory)
                record, raw = self.exports(root)
                if mutation == "prompt":
                    raw["payload"]["prompt"] = "changed"
                elif mutation == "usage":
                    record["metrics"]["input_sequence_length"]["value"] = 99
                elif mutation == "missing_done":
                    raw["responses"].pop()
                elif mutation == "error":
                    record["error"] = {"message": "failed"}
                elif mutation == "nan":
                    record["metrics"]["time_to_first_token"]["value"] = float("nan")
                elif mutation == "units":
                    record["metrics"]["time_to_first_token"]["unit"] = "seconds"
                elif mutation == "phase":
                    record["metadata"]["benchmark_phase"] = "warmup"
                (root / "profile_export.jsonl").write_text(
                    json.dumps(record) + "\n", encoding="utf-8"
                )
                (root / "profile_export_raw.jsonl").write_text(
                    json.dumps(raw) + "\n", encoding="utf-8"
                )
                if mutation == "duplicate":
                    with (root / "profile_export.jsonl").open(
                        "a", encoding="utf-8"
                    ) as stream:
                        stream.write(json.dumps(copy.deepcopy(record)) + "\n")
                with self.assertRaises(ValueError):
                    normalize_result(root, self.workload())
