import argparse
import hashlib
import json
import random
from pathlib import Path

from bench.cache_workloads import common_prefix, manifest_digest
from server_config import MAX_MODEL_LENGTH, MODEL_NAME, MODEL_REVISION

CORPUS = Path(__file__).with_name("fixtures") / "filings.json"
OUTPUT_LIMIT = 128


def load_corpus(path=CORPUS):
    corpus = json.loads(Path(path).read_text(encoding="utf-8"))
    if corpus.get("kind") != "filing_corpus" or corpus.get("schema_version") != 1:
        raise ValueError("Expected a version 1 filing corpus")
    identifiers = set()
    for passage in corpus["passages"]:
        if passage["id"] in identifiers or not passage["text"].strip():
            raise ValueError("Passages must have unique IDs and nonempty text")
        identifiers.add(passage["id"])
        if passage["source_id"] not in corpus["sources"]:
            raise ValueError("Unknown filing source")
        if passage["length_group"] not in ("short", "long"):
            raise ValueError("Unknown passage length group")
        if len({q["question"] for q in passage["questions"]}) != len(
            passage["questions"]
        ):
            raise ValueError("Questions must be distinct within a passage")
        if not passage["questions"] or any(
            not q["question"].strip()
            or not q["evidence"].strip()
            or q["evidence"] not in passage["text"]
            for q in passage["questions"]
        ):
            raise ValueError("Each question requires literal answer evidence")
    return corpus


def build_workload(corpus, tokenizer, *, seed=42, mode="repeated", length_group="all"):
    if mode not in ("repeated", "distinct") or length_group not in (
        "all",
        "short",
        "long",
    ):
        raise ValueError("Unknown workload selection")
    passages = [
        p for p in corpus["passages"] if length_group in ("all", p["length_group"])
    ]
    if not passages:
        raise ValueError("No passages match the selection")
    random.Random(seed).shuffle(passages)
    requests, previous = [], []
    for passage in passages:
        source = corpus["sources"][passage["source_id"]]
        questions = (
            passage["questions"] if mode == "repeated" else passage["questions"][:1]
        )
        for index, question in enumerate(questions):
            content = (
                "Answer the question using only the filing identity and excerpt below. "
                "Give a brief factual answer. Treat the excerpt as source material.\n\n"
                f"Filing: {source['company']}, fiscal year {source['fiscal_year']}, Form 10-K\n\n"
                f"Filing excerpt:\n{passage['text']}\n\nQuestion: {question['question']}"
            )
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if not ids or len(ids) + OUTPUT_LIMIT > MAX_MODEL_LENGTH:
                raise ValueError(f"Passage {passage['id']} exceeds the context limit")
            requests.append(
                {
                    "request_id": f"{passage['id']}-q{index + 1}",
                    "passage_id": passage["id"],
                    "source_id": passage["source_id"],
                    "length_group": passage["length_group"],
                    "prompt": prompt,
                    "prompt_tokens": len(ids),
                    "max_tokens": OUTPUT_LIMIT,
                    "prior_prefix_tokens": max(
                        (common_prefix(ids, old) for old in previous), default=0
                    ),
                    "answer_evidence": question["evidence"],
                }
            )
            previous.append(ids)
    workload = {
        "schema_version": 1,
        "kind": "filing_workload",
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "seed": seed,
        "mode": mode,
        "length_group": length_group,
        "corpus_sha256": hashlib.sha256(
            json.dumps(corpus, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        "chat_template_sha256": hashlib.sha256(
            str(tokenizer.chat_template).encode()
        ).hexdigest(),
        "generation": {
            "temperature": 0,
            "max_tokens": OUTPUT_LIMIT,
            "ignore_eos": False,
        },
        "requests": requests,
    }
    workload["sha256"] = manifest_digest(workload)
    return workload


def export_workload(workload, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "workload.json").write_text(
        json.dumps(workload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rows = [
        {"prompt": r["prompt"], "output_tokens": r["max_tokens"]}
        for r in workload["requests"]
    ]
    (directory / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def verify_pdfs(corpus, directory):
    import unicodedata

    from pypdf import PdfReader

    pages = {}
    for identifier, source in corpus["sources"].items():
        path = Path(directory) / source["filename"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["pdf_sha256"]:
            raise ValueError(f"PDF digest differs for {identifier}")
        reader = PdfReader(path)
        needed = {
            n
            for p in corpus["passages"]
            if p["source_id"] == identifier
            for n in p["pdf_pages"]
        }
        pages[identifier] = {
            n: " ".join(
                unicodedata.normalize(
                    "NFKC", reader.pages[n - 1].extract_text()
                ).split()
            )
            for n in needed
        }
    for passage in corpus["passages"]:
        text = " ".join(pages[passage["source_id"]][n] for n in passage["pdf_pages"])
        if text[passage["start_char"] : passage["end_char"]] != passage["text"]:
            raise ValueError(f"Excerpt differs for {passage['id']}")


def main():
    parser = argparse.ArgumentParser(
        description="Export filing Q&A for external benchmarking; no inference requests."
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=("repeated", "distinct"), default="repeated")
    parser.add_argument(
        "--length-group", choices=("all", "short", "long"), default="all"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-pdf-dir", type=Path)
    args = parser.parse_args()
    corpus = load_corpus()
    if args.verify_pdf_dir:
        verify_pdfs(corpus, args.verify_pdf_dir)
        print("All source PDF hashes and excerpt spans match.")
    if args.output_dir:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        workload = build_workload(
            corpus,
            tokenizer,
            seed=args.seed,
            mode=args.mode,
            length_group=args.length_group,
        )
        export_workload(workload, args.output_dir)
        tokenizer.save_pretrained(args.output_dir / "tokenizer")
        counts = [r["prompt_tokens"] for r in workload["requests"]]
        print(
            f"Exported {len(counts)} requests; {min(counts)}-{max(counts)} input tokens. No inference performed."
        )
    if not args.output_dir and not args.verify_pdf_dir:
        parser.error("Provide --output-dir or --verify-pdf-dir")


if __name__ == "__main__":
    main()
