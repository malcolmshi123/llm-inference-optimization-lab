import json
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from bench.cache_metrics import parse_metrics
from bench.filing_analysis import (
    summarize_profiles,
    summarize_session,
    validate_interval,
)
from tests.test_cache_metrics import metric_text


class FilingIntervalTests(unittest.TestCase):
    def test_counts_must_match_timed_requests_without_prior_inference(self):
        before = parse_metrics(metric_text())
        after = parse_metrics(metric_text(finished={"stop": 6}))
        self.assertEqual(validate_interval(before, after, 6), 6)
        for initial, final in ((0, 0), (0, 7), (1, 7)):
            with (
                self.subTest(initial=initial, final=final),
                self.assertRaises(ValueError),
            ):
                validate_interval(
                    parse_metrics(metric_text(finished={"stop": initial})),
                    parse_metrics(metric_text(finished={"stop": final})),
                    6,
                )

    def test_missing_and_aborted_completions_are_rejected(self):
        before = parse_metrics(metric_text(finished={"stop": 0, "abort": 0}))
        after = parse_metrics(metric_text(finished={"stop": 5, "abort": 1}))
        with self.assertRaises(ValueError):
            validate_interval(before, after, 6)
        with self.assertRaises(ValueError):
            validate_interval(parse_metrics(metric_text(finished={})), after, 6)


class SavedSessionTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1] / "inference-runs/filings/a10-study-01"

    def test_report_reproduces_saved_primary_metrics(self):
        report = summarize_session(self.root)
        saved = json.loads((self.root / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(row["completed"] for row in report["runs"]), 72)
        for name in ("r1", "r2"):
            self.assertEqual(
                report["comparisons"][name]["changes_pct"],
                saved["comparisons"][name]["changes_pct"],
            )
            self.assertTrue(report["comparisons"][name]["identical_generated_texts"])

    def test_report_rejects_modified_saved_workload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            shutil.copytree(self.root, root)
            path = root / "r1-off-long/workload.json"
            workload = json.loads(path.read_text(encoding="utf-8"))
            workload["requests"][0]["prompt"] += "changed"
            path.write_text(json.dumps(workload), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "workload or client results differ"
            ):
                summarize_session(root)

    def test_report_rejects_client_changes_between_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            shutil.copytree(self.root, root)
            for path in root.glob("r2-*/run.json"):
                run = json.loads(path.read_text(encoding="utf-8"))
                run.update(client_name="other-client", client_protocol="other-protocol")
                path.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same client"):
                summarize_session(root)

    def test_report_checks_cache_labels_against_recorded_treatments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            shutil.copytree(self.root, root)
            for path in root.glob("*/run.json"):
                run = json.loads(path.read_text(encoding="utf-8"))
                run["server"]["prefix_caching"] = not run["server"]["prefix_caching"]
                path.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cache reuse setting"):
                summarize_session(root)

    def test_report_rejects_swapped_treatment_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for destination, source in (
                ("r1-off-long", "r1-on-long"),
                ("r1-on-long", "r1-off-long"),
                ("r2-on-long", "r2-on-long"),
                ("r2-off-long", "r2-off-long"),
            ):
                shutil.copytree(self.root / source, root / destination)
            with self.assertRaisesRegex(ValueError, "Folder treatment"):
                summarize_session(root)

    def test_report_rejects_incorrect_execution_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            shutil.copytree(self.root, root)
            first = json.loads(
                (root / "r1-off-long/run.json").read_text(encoding="utf-8")
            )
            path = root / "r1-on-long/run.json"
            run = json.loads(path.read_text(encoding="utf-8"))
            for key in ("started_at", "ended_at"):
                run[key] = (
                    datetime.fromisoformat(first[key]) - timedelta(hours=1)
                ).isoformat()
            path.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Execution order"):
                summarize_session(root)


class SavedProfileTests(unittest.TestCase):
    root = SavedSessionTests.root

    def test_report_rejects_a_second_profile_treatment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("profile-off", "profile-on"):
                shutil.copytree(self.root / name, root / name)
            path = root / "profile-on/run.json"
            run = json.loads(path.read_text(encoding="utf-8"))
            run["server"]["max_num_batched_tokens"] = 4096
            path.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "max_num_batched_tokens"):
                summarize_profiles(root)

    def test_report_reproduces_saved_profile_pair(self):
        report = summarize_profiles(self.root)
        saved = json.loads(
            (self.root / "profiling-summary.json").read_text(encoding="utf-8")
        )
        self.assertAlmostEqual(
            report["summed_kernel_change_pct"], saved["summed_kernel_change_pct"]
        )
        self.assertEqual(report["captures"], saved["captures"])

    def test_report_rejects_annotation_counter_disagreement(self):
        with (
            patch(
                "bench.filing_analysis.interval_summary",
                return_value={"new_prefill_tokens": 1},
            ),
            self.assertRaisesRegex(ValueError, "context.*prefill"),
        ):
            summarize_profiles(self.root)
