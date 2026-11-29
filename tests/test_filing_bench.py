import copy
import json
import subprocess
import sys
import unittest
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import httpx

from bench.aiperf_client import AIPERF_VERSION
from bench.filing_bench import (
    benchmark_command,
    client_version,
    compare_runs,
    finalize_run,
    load_bundle,
    run_benchmark,
    runtime_gpu_identity,
    validate_gpu_set,
)
from bench.filing_workloads import build_workload, export_workload
from server_config import ServerConfig
from tests import test_filing_workloads
from tests.test_cache_metrics import metric_text


class FilingBenchTests(unittest.TestCase):
    def setUp(self):
        installed = patch("bench.filing_bench.version", return_value=AIPERF_VERSION)
        installed.start()
        self.addCleanup(installed.stop)

    def test_missing_external_client_has_actionable_setup_error(self):
        with (
            patch("bench.filing_bench.version", side_effect=PackageNotFoundError),
            self.assertRaisesRegex(ValueError, "AIPerf.*requirements-benchmark"),
        ):
            client_version()

    def test_missing_startup_line_reports_incomplete_log_without_running_client(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            workload = build_workload(
                test_filing_workloads.FilingWorkloadTests().corpus(),
                test_filing_workloads.Tokenizer(),
            )
            export_workload(workload, bundle)
            log = root / "server.log"
            log.write_text("Application startup complete.\n")
            with (
                patch("bench.filing_bench.run_client") as execute,
                self.assertRaisesRegex(ValueError, "missing.*startup command"),
            ):
                run_benchmark(bundle, root / "run", None, ServerConfig(), log, 1.0, 1)
            execute.assert_not_called()
            self.assertFalse((root / "run").exists())

    def test_external_command_preserves_order_eos_and_explicit_load(self):
        command = benchmark_command(Path("bundle"), Path("out"), 6, 2.0, 8, False)
        self.assertEqual(command[:3], [sys.executable, "-m", "aiperf"])
        self.assertEqual(
            command[command.index("--dataset-sampling-strategy") + 1], "sequential"
        )
        self.assertNotIn("--warmup-request-count", command)
        self.assertEqual(command[command.index("--request-rate") + 1], "2.0")
        self.assertEqual(command[command.index("--request-count") + 1], "6")

    def test_expected_gpu_rejects_missing_or_wrong_identity_before_requests(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            workload = build_workload(
                test_filing_workloads.FilingWorkloadTests().corpus(),
                test_filing_workloads.Tokenizer(),
            )
            export_workload(workload, bundle)
            log = root / "server.log"
            for device in (
                None,
                {
                    "name": "NVIDIA A10G",
                    "uuid": "GPU-test",
                    "memory_mib": 22731,
                    "driver_version": "580",
                },
            ):
                log.write_text(
                    "Starting vLLM server with command: "
                    + " ".join(ServerConfig().command())
                    + (
                        "\nRuntime GPU identity: " + json.dumps(device)
                        if device
                        else ""
                    )
                )
                with (
                    self.subTest(device=device),
                    self.assertRaisesRegex(
                        ValueError, "Expected actual GPU NVIDIA A10"
                    ),
                ):
                    run_benchmark(
                        bundle,
                        root / "run",
                        None,
                        ServerConfig(),
                        log,
                        1.0,
                        1,
                        expected_gpu="NVIDIA A10",
                    )
                self.assertFalse((root / "run").exists())

    def test_altered_external_dataset_is_rejected(self):
        with TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            workload = build_workload(
                test_filing_workloads.FilingWorkloadTests().corpus(),
                test_filing_workloads.Tokenizer(),
            )
            export_workload(workload, bundle)
            self.assertEqual(load_bundle(bundle), workload)
            path = bundle / "requests.jsonl"
            path.write_text(path.read_text().replace("software", "hardware"))
            with self.assertRaisesRegex(ValueError, "dataset differs"):
                load_bundle(bundle)

    def test_external_failure_is_saved_and_secrets_are_redacted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            workload = build_workload(
                test_filing_workloads.FilingWorkloadTests().corpus(),
                test_filing_workloads.Tokenizer(),
            )
            export_workload(workload, bundle)
            log = root / "server.log"
            log.write_text(
                "Starting vLLM server with command: "
                + " ".join(ServerConfig().command())
                + '\nRuntime GPU identity: {"name":"NVIDIA A10","uuid":"GPU-test","memory_mib":23028,"driver_version":"580"}'
            )
            client = httpx.Client(
                base_url="https://test.example",
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(200, text=metric_text())
                ),
            )

            def execute(command, **kwargs):
                self.assertEqual(command.count("--header"), 2)
                self.assertIn("Modal-Key:SECRET", command)
                self.assertIn("Modal-Secret:SECRET2", command)
                return subprocess.CompletedProcess(
                    command,
                    1,
                    "failure SECRET https://test.example/?__modal_attempt_token=RETRY_PRIVATE&other=ok",
                    "",
                )

            with (
                patch("bench.filing_bench.run_client", side_effect=execute),
                patch.dict(
                    "os.environ",
                    {"MODAL_PROXY_KEY": "SECRET", "MODAL_PROXY_SECRET": "SECRET2"},
                ),
                self.assertRaisesRegex(ValueError, "external"),
            ):
                run_benchmark(bundle, root / "run", client, ServerConfig(), log, 2.0, 8)
            saved = json.loads((root / "run/run.json").read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertNotIn("SECRET", (root / "run/client.log").read_text())
            self.assertNotIn("RETRY_PRIVATE", (root / "run/client.log").read_text())

    def test_external_timeout_preserves_redacted_partial_logs_and_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            export_workload(
                build_workload(
                    test_filing_workloads.FilingWorkloadTests().corpus(),
                    test_filing_workloads.Tokenizer(),
                ),
                bundle,
            )
            log = root / "server.log"
            log.write_text(
                "Starting vLLM server with command: "
                + " ".join(ServerConfig().command())
                + '\nRuntime GPU identity: {"name":"NVIDIA A10","uuid":"GPU-test","memory_mib":23028,"driver_version":"580"}'
            )
            client = httpx.Client(
                base_url="https://test.example",
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(200, text=metric_text())
                ),
            )
            with (
                patch.dict("os.environ", {"MODAL_PROXY_KEY": "SECRET"}),
                patch(
                    "bench.filing_bench.run_client",
                    side_effect=subprocess.TimeoutExpired(
                        "external-client",
                        180,
                        output=b"waiting SECRET",
                        stderr=b" timeout",
                    ),
                ) as execute,
                self.assertRaisesRegex(ValueError, "timed out"),
            ):
                run_benchmark(bundle, root / "run", client, ServerConfig(), log, 2.0, 8)
            self.assertEqual(execute.call_args.kwargs["timeout"], 180)
            saved = json.loads((root / "run/run.json").read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["client_timeout_seconds"], 180)
            self.assertIn("waiting [REDACTED]", (root / "run/client.log").read_text())
            self.assertNotIn("SECRET", json.dumps(saved))

    def test_comparison_rejects_different_client_or_idle_timeouts(self):
        for field in ("client", "idle"):
            left, right = self.pair()
            if field == "client":
                right["client_timeout_seconds"] = 180
            else:
                right["server"]["scaledown_window_seconds_declared"] = 900
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "controls differ"),
            ):
                compare_runs(left, right, "cache")

    def pair(self):
        base = {
            "kind": "filing_bench",
            "status": "completed",
            "profile": False,
            "workload_sha256": "same",
            "request_rate": 2.0,
            "concurrency": 8,
            "client_version": AIPERF_VERSION,
            "server": {
                "runtime_gpu": {
                    "name": "NVIDIA L4",
                    "uuid": "GPU-test",
                    "memory_mib": 23028,
                    "driver_version": "580",
                },
                "prefix_caching": False,
                "max_num_batched_tokens": 2048,
                "process_start_time_seconds": 100,
            },
            "result": {
                "completed": 6,
                "median_ttft_ms": 100,
                "median_e2el_ms": 200,
                "output_throughput": 10,
                "request_throughput": 1,
            },
        }
        other = copy.deepcopy(base)
        other["server"].update(prefix_caching=True, process_start_time_seconds=101)
        other["result"]["median_ttft_ms"] = 75
        return base, other

    def test_comparison_rejects_different_clients_with_equal_version_strings(self):
        left, right = self.pair()
        right.update(client_name="aiperf", client_protocol="aiperf-inputs-json-v1")
        with self.assertRaisesRegex(ValueError, "client"):
            compare_runs(left, right, "cache")

    def test_metrics_follow_modal_retry_redirects(self):
        original = httpx.MockTransport

        def transport(handler):
            def redirect(request):
                if not request.url.query:
                    return httpx.Response(
                        303, headers={"Location": "/metrics?__modal_attempt_token=test"}
                    )
                return handler(request)

            return original(redirect)

        with patch(
            "tests.test_filing_bench.httpx.MockTransport", side_effect=transport
        ):
            self.test_success_records_server_restart_checks_and_invocation_scope()

    def test_success_records_server_restart_checks_and_invocation_scope(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            workload = build_workload(
                test_filing_workloads.FilingWorkloadTests().corpus(),
                test_filing_workloads.Tokenizer(),
            )
            export_workload(workload, bundle)
            log = root / "server.log"
            log.write_text(
                "Starting vLLM server with command: "
                + " ".join(ServerConfig().command())
                + '\nRuntime GPU identity: {"name":"NVIDIA A10","uuid":"GPU-test","memory_mib":23028,"driver_version":"580"}'
            )
            completion_counts = iter((0, 6, 0))
            client = httpx.Client(
                base_url="https://test.example",
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(
                        200,
                        text=metric_text(finished={"stop": next(completion_counts)}),
                    )
                ),
            )

            normalized = {
                "completed": 6,
                "input_lens": [r["prompt_tokens"] for r in workload["requests"]],
            }
            with (
                patch(
                    "bench.filing_bench.run_client",
                    return_value=subprocess.CompletedProcess([], 0, "done", ""),
                ),
                patch("bench.filing_bench.normalize_result", return_value=normalized),
            ):
                record = run_benchmark(
                    bundle, root / "run", client, ServerConfig(), log, 2.0, 8
                )
                self.assertEqual(record["status"], "completed")
                self.assertEqual(record["verified_completions"], 6)
                self.assertIn("preflight", record["metric_scope"])
                with self.assertRaisesRegex(ValueError, "fresh"):
                    run_benchmark(
                        bundle,
                        root / "reused",
                        client,
                        ServerConfig(),
                        log,
                        2.0,
                        8,
                        record,
                    )

    def test_compare_checks_controls_and_reports_direction_without_claiming_significance(
        self,
    ):
        left, right = self.pair()
        self.assertEqual(
            compare_runs(left, right, "cache")["changes_pct"]["median_ttft_ms"], -25
        )
        for field, value in (
            ("profile", True),
            ("workload_sha256", "different"),
            ("status", "failed"),
            ("request_rate", 3),
        ):
            bad = copy.deepcopy(right)
            bad[field] = value
            with self.assertRaises(ValueError):
                compare_runs(left, bad, "cache")
        right["server"]["process_start_time_seconds"] = 100
        with self.assertRaisesRegex(ValueError, "fresh"):
            compare_runs(left, right, "cache")

    def test_scheduling_comparison_holds_cache_setting_fixed(self):
        left, right = self.pair()
        right["server"].update(prefix_caching=False, max_num_batched_tokens=4096)
        self.assertEqual(
            compare_runs(left, right, "scheduling")["treatment"], "scheduling"
        )
        right["server"]["prefix_caching"] = True
        with self.assertRaisesRegex(ValueError, "exactly"):
            compare_runs(left, right, "scheduling")

    def test_comparison_rejects_different_measurement_paths(self):
        left, right = self.pair()
        left["measurement_path"] = "modal-web-server"
        right["measurement_path"] = "modal-asgi-loopback-v1"
        with self.assertRaisesRegex(ValueError, "measurement path"):
            compare_runs(left, right, "cache")

    def test_legacy_proxy_record_cannot_be_mixed_with_direct_server(self):
        left, right = self.pair()
        right["server"]["runtime_gpu"]["container_id"] = "ta-proxy"
        with self.assertRaisesRegex(ValueError, "session changed"):
            compare_runs(left, right, "cache")

    def test_comparison_rejects_different_observed_gpu_models(self):
        left, right = self.pair()
        left["server"]["runtime_gpu"] = {
            "name": "NVIDIA A10",
            "memory_mib": 22731,
            "driver_version": "test-driver",
            "uuid": "gpu-left",
        }
        right["server"]["runtime_gpu"] = {
            **left["server"]["runtime_gpu"],
            "name": "NVIDIA A10G",
            "uuid": "gpu-right",
        }
        with self.assertRaisesRegex(ValueError, "GPU hardware"):
            compare_runs(left, right, "cache")

    def test_unverified_hardware_cannot_form_a_new_comparison(self):
        left, right = self.pair()
        del left["server"]["runtime_gpu"]
        with self.assertRaisesRegex(ValueError, "verified GPU identity"):
            compare_runs(left, right, "cache")

    def test_gpu_identity_parsing_and_hardware_match(self):
        device = {
            "name": "NVIDIA A10",
            "memory_mib": 22731,
            "driver_version": "test-driver",
            "uuid": "gpu-left",
        }
        self.assertEqual(
            runtime_gpu_identity("Runtime GPU identity: " + json.dumps(device)), device
        )
        self.assertIsNone(runtime_gpu_identity("Old startup log"))
        with self.assertRaisesRegex(ValueError, "Invalid runtime GPU"):
            runtime_gpu_identity(
                "Runtime GPU identity: " + json.dumps({**device, "memory_mib": 0})
            )
        left, right = self.pair()
        left["server"]["runtime_gpu"] = device
        right["server"]["runtime_gpu"] = {**device, "uuid": "gpu-right"}
        self.assertEqual(
            compare_runs(left, right, "cache")["hardware_validation"], "matched"
        )

    def test_entire_set_requires_one_observed_gpu_even_for_fallback_models(self):
        for name in ("NVIDIA L4", "NVIDIA A10", "NVIDIA A10G"):
            left, right = self.pair()
            for run in (left, right):
                run["server"]["runtime_gpu"]["name"] = name
            runs = [left, right, copy.deepcopy(left), copy.deepcopy(right)]
            self.assertEqual(validate_gpu_set(runs)["run_count"], 4)
            runs[-1]["server"]["runtime_gpu"]["name"] = "NVIDIA T4"
            with self.assertRaisesRegex(ValueError, "GPU hardware"):
                validate_gpu_set(runs)

    def test_set_validation_rejects_unknown_or_incomplete_hardware(self):
        left, right = self.pair()
        with self.assertRaisesRegex(ValueError, "at least two"):
            validate_gpu_set([left])
        with self.assertRaisesRegex(ValueError, "Expected actual GPU"):
            validate_gpu_set([left, right], "NVIDIA A10")
        for key, value in (("memory_mib", 1), ("driver_version", "different")):
            altered = copy.deepcopy(right)
            altered["server"]["runtime_gpu"][key] = value
            with self.assertRaisesRegex(ValueError, "GPU hardware"):
                validate_gpu_set([left, altered])
        right["status"] = "failed"
        with self.assertRaisesRegex(ValueError, "completed"):
            validate_gpu_set([left, right])


class FilingCleanupTests(unittest.TestCase):
    def test_redaction_failure_still_stops_profiler_and_records_failure(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            record = {"status": "completed", "profile": True}
            client = MagicMock()
            client.post.return_value.status_code = 200
            with patch(
                "bench.filing_bench.redact_artifacts", side_effect=OSError("private")
            ):
                finalize_run(
                    record,
                    output,
                    client,
                    lambda value: value.replace("private", "[REDACTED]"),
                )
            client.post.assert_called_once_with("/stop_profile")
            saved = json.loads((output / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "failed")
            self.assertIn("ended_at", saved)
            self.assertNotIn("private", json.dumps(saved))


if __name__ == "__main__":
    unittest.main()
