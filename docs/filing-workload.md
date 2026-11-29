# Filing Q&A workload

The current study tests caching, scheduling, and a separate profiling diagnostic
on one A10 using AIPerf from native Windows Git Bash. See the [findings](../README.md)
and [complete evidence](../inference-runs/filings/a10-study-01/study-summary.json).

## Corpus and export


[`bench/fixtures/filings.json`](../bench/fixtures/filings.json) contains 12 prose
excerpts and 36 questions from six FY2024/FY2025 Apple, Alphabet, and Microsoft
filings. It records public SEC URLs, supplied PDF SHA-256 hashes, one-based PDF
page numbers, and extraction character spans. No takehome instructions, private
application code, evaluation cases, private paths, or PDFs are included.

Extraction uses pypdf 7.2.0, Unicode NFKC, and whitespace collapse per page. Pages
are joined with one space before selecting character spans. Excerpts end at
section boundaries, not token targets; some multi-page excerpts retain page
furniture. Tables were avoided. Evidence checks source grounding, not whether a
model answers correctly. SEC links identify underlying filings; PDF hashes
identify the supplied browser renders, which can differ from other renders.

Use the Python environment from [shared setup](reproduction.md#shared-setup).
Export downloads only the pinned tokenizer and performs no inference:

```bash
python -m bench.filing_workloads --length-group short --mode repeated \
  --output-dir .cache/filings-short
python -m bench.filing_workloads --length-group long --mode repeated --seed 42 \
  --output-dir .cache/filings-long-v2
python -m bench.filing_workloads --length-group long --mode repeated --seed 43 \
  --output-dir .cache/filings-long-v2-r2
```

Each directory contains `workload.json`, `requests.jsonl`, and the saved pinned
tokenizer. Existing directories are refused. Seeded passage order is repeatable;
questions retain their authored order within passages. Prompts contain no random
IDs, padding, repeated filler, or imposed overlap percentage. Already formatted
prompts require the external tool to skip another chat template. Inputs plus the
128-token output allowance must fit 4096 tokens; normal EOS stopping is enabled.

`repeated` asks all three questions per excerpt, grouped by excerpt. `distinct`
asks only the first question per excerpt. It is lower-reuse, not zero-reuse:
instructions and boilerplate can overlap. Compare cache off/on within a mode;
different modes have different question counts. Prefer separate short/long runs
to avoid putting nested excerpts in the same run. Recorded longest prefixes
shared with prior requests describe potential reuse, not observed hits.

Normal reproduction uses the checked-in excerpts and does not require the
original PDFs or a PDF parser. If you change excerpts or want to verify their
hashes and extraction spans against your exact PDFs, install the optional parser:

```bash
python -m pip install pypdf==7.2.0
python -m bench.filing_workloads --verify-pdf-dir /path/to/pdfs
```

## Client and measurement controls

Install `requirements-benchmark.txt` using the [Windows setup](reproduction.md).
It includes the base requirements and AIPerf 0.14.0. The client sends HTTP to
Modal; it loads no model weights locally.

The adapter writes AIPerf `inputs.json` from the validated export. Verbatim
payload replay avoids a second chat template. Sequential sampling, an exact
request count, one asynchronous worker, Poisson arrivals, seed 42, and a
concurrency cap are explicit. One worker supports multiple in-flight requests.
Temperature is zero, output is capped at 128 tokens, and normal EOS is enabled.
Readiness inference and warmups are disabled. See [AIPerf load controls](https://docs.nvidia.com/aiperf/benchmark-modes/load-generator-options-reference).

The runner checks payload equality, dispatch order, terminal completion, and
server-reported token counts. Full-response latency is AIPerf's
`time_to_first_token + full_decode_duration`; its `request_latency` ends at the
last content chunk. Throughput uses AIPerf's aggregate observation window.
See [metric definitions](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference).

Every run records client name/version/protocol and the serving path. Comparisons
reject mismatches. Proxy headers are omitted from saved commands and redacted
from text artifacts. Timeout or cancellation stops the client process tree;
cleanup preserves the final run status and attempts profiler shutdown.

## Collect the complete suite

Load your saved Windows credentials as described in [authentication](reproduction.md#endpoint-and-authentication).
Use fresh output names; existing output directories are refused.

```bash
(
  set -e
  export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
  trap 'python -m modal app stop llm-inference-optimization-lab --env main --yes' EXIT
  python -m modal deploy modal_session_app.py --env main
  python -m bench.filing_session --suite all \
    --bundle-r1 .cache/filings-long-v2 \
    --bundle-r2 .cache/filings-long-v2-r2 \
    --output-dir inference-runs/filings/NEW-STUDY
  mkdir -p inference-runs/filings/NEW-STUDY/profile-off/traces
  mkdir -p inference-runs/filings/NEW-STUDY/profile-on/traces
  python -m modal volume get inference-lab-profiles NEW-STUDY-off \
    inference-runs/filings/NEW-STUDY/profile-off/traces --env main
  python -m modal volume get inference-lab-profiles NEW-STUDY-on \
    inference-runs/filings/NEW-STUDY/profile-on/traces --env main
)
```

Replace `NEW-STUDY` consistently with a short unique name using letters,
digits, hyphens, or underscores. The controller resolves the endpoint itself.
After the stop command, verify `python -m modal app list --env main` shows the
deployment stopped; state changes may take a few seconds to appear.

| Sequence | Condition | Passage order | Cache | Budget | Profiling |
|---|---|---|---|---:|---|
| 1–2 | Cache round 1 | Seed 42 | Off, on | 2048 | Off |
| 3–4 | Cache round 2 | Seed 43 | On, off | 2048 | Off |
| 5–6 | Scheduling round 1 | Seed 42 | Off | 2048, 4096 | Off |
| 7–8 | Scheduling round 2 | Seed 43 | Off | 4096, 2048 | Off |
| 9–10 | GPU diagnostic | Seed 42 | Off, on | 2048 | On |

Each condition starts a fresh engine and sends 18 requests at 8/s with cap 8.
The private configuration method restarts vLLM without acquiring another GPU.
Three health probes before and after each run are outside the measured window
and do not prime document caches. `--suite cache` collects only the first four
conditions; it is the default to avoid starting a larger study accidentally.

New deployments request A10 and accept an observed A10 or A10G. Once assigned,
the controller requires the exact same GPU model, UUID, memory, driver,
container, cloud, and region throughout. No substitution is allowed mid-set.
The recorded study also held the pool at one minimum/maximum container; its
allocation settings are retained with the evidence. The 900-second idle window
and identity checks remain important when reproducing a set.

`session.json` records collection status. Per-run directories retain raw client
exports, normalized results, workload manifests, and metric snapshots. The
controller stops the final engine and commits the profiler volume before
download. Completed request collection alone does not validate downloaded GPU
traces; run the [offline checks](validation.md) before using conclusions.

## Individual runs and diagnostics

`modal_app.py` serves a direct endpoint for smoke checks or individual runs.
Set `INFERENCE_LAB_PREFIX_CACHING` and `INFERENCE_LAB_MAX_NUM_BATCHED_TOKENS`
before deploying. Set `INFERENCE_LAB_PROFILE_SESSION` only for a diagnostic.
Resolve the URL from deployment output and load `VLLM_BASE_URL` in the shell.

```bash
python -m bench.filing_bench run \
  --bundle .cache/filings-long-v2 --prefix-caching off --token-budget 2048 \
  --request-rate 8 --concurrency 8 \
  --server-log /path/to/current-startup.log \
  --output-dir inference-runs/filings/NEW-RUN
```

The runner checks actual GPU identity and the exact startup command. Use a fresh
engine with zero prior completions, no other clients, and a fresh output path.
For a direct A10G assignment, `--expected-gpu 'NVIDIA A10G'` can require that
exact observed name. Use the same serving path throughout a comparison.

Capture full startup logs in UTF-8, without filtering out parts of the command:

```bash
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 \
  python -m modal app logs llm-inference-optimization-lab --env main \
  --since 1h --source stdout > .cache/current-startup.log
```

## Result retention

Keep the final validated study and the raw evidence behind its conclusions.
After inspection, move superseded studies, smoke runs, failures, disposable
dataset caches, and duplicate reports into the ignored `archive/` directory.
Do not overwrite a failed attempt or delete a regression to improve the result.
The current active evidence is `inference-runs/filings/a10-study-01/`; previous
L4, mixed-device, synthetic, and setup attempts are archived locally.
