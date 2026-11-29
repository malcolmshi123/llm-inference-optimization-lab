import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.filing_workloads import build_workload, export_workload, load_corpus


class Tokenizer:
    chat_template = "test-template"

    def apply_chat_template(self, messages, **kwargs):
        return "<user>" + messages[0]["content"] + "<assistant>"

    def encode(self, text, **kwargs):
        return list(text.encode())


class FilingWorkloadTests(unittest.TestCase):
    def test_corpus_has_six_sources_and_literal_answer_evidence(self):
        corpus = load_corpus()
        self.assertEqual(len(corpus["sources"]), 6)
        self.assertEqual(len({p["id"] for p in corpus["passages"]}), 12)
        for passage in corpus["passages"]:
            self.assertIn(passage["source_id"], corpus["sources"])
            self.assertEqual(len(passage["questions"]), 3)
            for question in passage["questions"]:
                self.assertIn(question["evidence"], passage["text"])

    def corpus(self):
        return {
            "sources": {"source": {"company": "Test Company", "fiscal_year": 2024}},
            "passages": [
                {
                    "id": f"p{i}",
                    "source_id": "source",
                    "length_group": "short",
                    "text": f"Company {i} sells software.",
                    "questions": [
                        {"question": q, "evidence": "software"}
                        for q in ("What is sold?", "What product is mentioned?")
                    ],
                }
                for i in range(3)
            ],
        }

    def test_order_is_replayable_without_padding_or_forced_overlap(self):
        corpus = self.corpus()
        first = build_workload(corpus, Tokenizer(), seed=42)
        self.assertIn(
            "Filing: Test Company, fiscal year 2024", first["requests"][0]["prompt"]
        )
        self.assertEqual(first, build_workload(corpus, Tokenizer(), seed=42))
        self.assertEqual(len(first["requests"]), 6)
        self.assertEqual(len({r["prompt"] for r in first["requests"]}), 6)
        for request in first["requests"]:
            passage = next(
                p for p in corpus["passages"] if p["id"] == request["passage_id"]
            )
            self.assertEqual(request["prompt"].count(passage["text"]), 1)
            self.assertNotIn(request["request_id"], request["prompt"])
        self.assertGreater(first["requests"][1]["prior_prefix_tokens"], 0)

    def test_filters_and_context_limit(self):
        corpus = self.corpus()
        distinct = build_workload(corpus, Tokenizer(), mode="distinct")
        self.assertEqual(len(distinct["requests"]), 3)
        self.assertEqual(len({r["passage_id"] for r in distinct["requests"]}), 3)
        corpus["passages"][0]["text"] = "x" * 4096
        with self.assertRaisesRegex(ValueError, "context"):
            build_workload(corpus, Tokenizer())
        with self.assertRaisesRegex(ValueError, "No passages"):
            build_workload(self.corpus(), Tokenizer(), length_group="long")

    def test_export_keeps_raw_prompts_and_refuses_overwrite(self):
        workload = build_workload(self.corpus(), Tokenizer())
        with TemporaryDirectory() as directory:
            output = Path(directory) / "export"
            export_workload(workload, output)
            rows = [
                json.loads(line)
                for line in (output / "requests.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [r["prompt"] for r in rows], [r["prompt"] for r in workload["requests"]]
            )
            with self.assertRaises(FileExistsError):
                export_workload(workload, output)

    def test_pinned_tokenizer_fits_corpus_without_enforcing_overlap(self):
        import os

        from transformers import AutoTokenizer

        from server_config import MODEL_NAME, MODEL_REVISION

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                MODEL_NAME, revision=MODEL_REVISION, local_files_only=True
            )
        except OSError:
            if os.environ.get("INFERENCE_LAB_REQUIRE_TOKENIZER") == "true":
                raise
            self.skipTest("Pinned tokenizer is not cached")
        workload = build_workload(load_corpus(), tokenizer)
        self.assertEqual(len(workload["requests"]), 36)
        for request in workload["requests"]:
            self.assertLessEqual(request["prompt_tokens"] + request["max_tokens"], 4096)
        counts = {
            group: [
                r["prompt_tokens"]
                for r in workload["requests"]
                if r["length_group"] == group
            ]
            for group in ("short", "long")
        }
        self.assertLess(max(counts["short"]), min(counts["long"]))


if __name__ == "__main__":
    unittest.main()
