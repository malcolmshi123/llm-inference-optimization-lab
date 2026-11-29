import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from bench.filing_session import run_session, study_conditions
from bench.filing_workloads import build_workload, export_workload
from tests import test_filing_workloads


class FilingSessionTests(unittest.TestCase):
    def test_full_suite_preserves_treatment_order_and_separates_profiles(self):
        conditions = study_conditions("all", "a10-study")
        self.assertEqual(len(conditions), 10)
        self.assertEqual(
            [c.config.prefix_caching for c in conditions[:4]],
            [False, True, True, False],
        )
        self.assertEqual(
            [c.config.max_num_batched_tokens for c in conditions[4:8]],
            [2048, 4096, 4096, 2048],
        )
        self.assertTrue(all(not c.config.prefix_caching for c in conditions[4:8]))
        self.assertTrue(all(c.config.profile_session is None for c in conditions[:8]))
        self.assertEqual(
            [c.config.profile_session for c in conditions[8:]],
            ["a10-study-off", "a10-study-on"],
        )
        self.assertEqual(
            [c.round_name for c in conditions[4:8]], ["r1", "r1", "r2", "r2"]
        )
        self.assertEqual(len({c.name for c in conditions}), 10)

    def test_missing_either_bundle_fails_before_remote_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "valid"
            export_workload(
                build_workload(
                    test_filing_workloads.FilingWorkloadTests().corpus(),
                    test_filing_workloads.Tokenizer(),
                ),
                valid,
            )
            missing = root / "missing"
            for index, bundles in enumerate(
                ({"r1": missing, "r2": valid}, {"r1": valid, "r2": missing})
            ):
                instance = MagicMock()
                instance.serve.get_web_url.return_value = "https://example.test"
                instance.configure.remote.side_effect = AssertionError(
                    "Remote configuration before preflight"
                )
                with (
                    self.subTest(bundles=bundles),
                    patch.dict(
                        "os.environ",
                        MODAL_PROXY_KEY="private",
                        MODAL_PROXY_SECRET="private",
                    ),
                    patch("bench.filing_session.client_version") as version,
                ):
                    with self.assertRaises(FileNotFoundError):
                        run_session(instance, root / f"run-{index}", bundles)
                    instance.configure.remote.assert_not_called()
                    version.assert_not_called()

    def test_invalid_client_fails_before_remote_configuration(self):
        instance = MagicMock()
        instance.serve.get_web_url.return_value = "https://example.test"
        instance.configure.remote.side_effect = AssertionError(
            "Remote configuration before preflight"
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("bench.filing_session.load_bundle"),
            patch(
                "bench.filing_session.client_version",
                side_effect=ValueError("client installation"),
            ),
            patch.dict(
                "os.environ", MODAL_PROXY_KEY="private", MODAL_PROXY_SECRET="private"
            ),
        ):
            with self.assertRaisesRegex(ValueError, "client installation"):
                run_session(
                    instance,
                    Path(directory) / "run",
                    {"r1": Path("one"), "r2": Path("two")},
                )
            instance.configure.remote.assert_not_called()

    def test_configuration_failure_leaves_a_session_record(self):
        instance = MagicMock()
        instance.serve.get_web_url.return_value = "https://example.test"
        instance.configure.remote.side_effect = RuntimeError("PRIVATE")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                "os.environ", MODAL_PROXY_KEY="private", MODAL_PROXY_SECRET="private"
            ),
            patch("bench.filing_session.load_bundle"),
            patch("bench.filing_session.client_version", return_value="0.14.0"),
        ):
            root = Path(directory) / "run"
            with self.assertRaises(RuntimeError):
                run_session(instance, root, {"r1": Path("one"), "r2": Path("two")})
            saved = (root / "session.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(saved)["status"], "failed")
            self.assertNotIn("PRIVATE", saved)

    def test_replacement_container_stops_before_next_benchmark(self):
        device = {
            "name": "NVIDIA A10",
            "uuid": "GPU-one",
            "memory_mib": 23034,
            "driver_version": "test",
            "container_id": "ta-one",
            "cloud_provider": "gcp",
            "region": "us-west",
        }
        instance = MagicMock()
        instance.serve.get_web_url.return_value = "https://example.test"
        instance.configure.remote.side_effect = [
            {"runtime_gpu": device, "startup_command": ["vllm"], "backend_pid": 1},
            {
                "runtime_gpu": {**device, "container_id": "ta-two"},
                "startup_command": ["vllm"],
                "backend_pid": 2,
            },
        ]

        def complete(bundle, output, *args, **kwargs):
            output.mkdir()
            return {"result": {"completed": 18}}

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                "os.environ",
                MODAL_PROXY_KEY="private",
                MODAL_PROXY_SECRET="private",
            ),
            patch("bench.filing_session.httpx.Client"),
            patch("bench.filing_session.load_bundle"),
            patch("bench.filing_session.client_version", return_value="0.14.0"),
            patch("bench.filing_session.health_probes"),
            patch(
                "bench.filing_session.run_benchmark", side_effect=complete
            ) as benchmark,
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(ValueError, "session changed"):
                run_session(
                    instance,
                    Path(directory) / "set",
                    {"r1": Path("bundle"), "r2": Path("other")},
                )
            self.assertEqual(benchmark.call_count, 1)
            self.assertEqual(instance.configure.remote.call_count, 2)
            self.assertTrue((Path(directory) / "set/r1-on-long-receipt.json").exists())
