import hashlib
import json
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from bench.filing_figures import generate_figures, load_measurements

STUDY = Path(__file__).resolve().parents[1] / "inference-runs/filings/a10-study-01"


class FilingFigureTests(unittest.TestCase):
    def test_measurements_keep_rounds_and_treatments_separate(self):
        data = load_measurements(STUDY)
        for name in ("r1-off-long", "r1-on-long", "r2-off-long", "r2-on-long"):
            raw = json.loads((STUDY / name / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(data["runs"][name]["result"], raw["result"])
        self.assertEqual(data["profiles"]["captures"]["off"]["context_tokens"], 24154)
        self.assertEqual(data["profiles"]["captures"]["on"]["context_tokens"], 8186)

    def test_figures_export_source_values_without_changing_evidence(self):
        before = {
            p: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in STUDY.rglob("*")
            if p.is_file()
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "figures"
            generate_figures(STUDY, output)
            self.assertEqual(len(list(output.glob("*.svg"))), 4)
            self.assertEqual(len(list(output.glob("*.png"))), 4)
            for svg in output.glob("*.svg"):
                root = ET.parse(svg).getroot()
                description = root.find(
                    ".//{http://purl.org/dc/elements/1.1/}description"
                )
                metadata = json.loads(description.text)
                self.assertEqual(len(metadata["source_sha256"]), 10)
                self.assertEqual(
                    metadata["measurements"]["r1-off-long"]["median_ttft_ms"], 1032.4622
                )
            self.assertTrue(
                (output / "01_cache_latency.png")
                .read_bytes()
                .startswith(b"\x89PNG\r\n\x1a\n")
            )
        self.assertEqual(
            before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
        )

    def test_mixed_hardware_is_rejected_before_export(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory) / "study"
            shutil.copytree(STUDY, study)
            path = study / "r1-budget4096-long/run.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            record["server"]["runtime_gpu"]["name"] = "NVIDIA L4"
            path.write_text(json.dumps(record), encoding="utf-8")
            output = Path(directory) / "figures"
            with self.assertRaisesRegex(ValueError, "hardware"):
                generate_figures(study, output)
            self.assertFalse(output.exists())
