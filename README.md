# LLM Inference Optimization Lab

**Measuring document Q&A serving performance with vLLM, Modal, and AIPerf.**

Several questions about the same document can reuse its KV cache. This project
measures that reuse, tests a scheduling tradeoff, and checks GPU traces against
server counters. The client runs from native Windows Git Bash; the GPU runs on
Modal. No local GPU, PyTorch, vLLM installation, or WSL is required.

The workload uses public Apple, Alphabet, and Microsoft FY2024/FY2025 10-K
excerpts. Questions are AI-authored and curated against answer evidence. AIPerf
simulates arrivals; this is a serving experiment, with no production traffic or
validated answer-accuracy claim.

## System architecture

![Curated filing prompts feed AIPerf on Windows; authenticated streaming requests reach vLLM on Modal A10, and saved client results, server metrics, and separate GPU traces feed offline analysis.](figures/system-architecture.svg)

The Python runner restarts vLLM for each condition inside one retained Modal
container via the Modal SDK. AIPerf sends requests through the authenticated
streaming proxy. Saved results, Prometheus snapshots, and separate profiling
traces are validated offline. [Editable diagram](figures/system-architecture.html).

## Findings

The [validated A10 study](inference-runs/filings/a10-study-01/study-summary.json)
completed 180 requests across ten fresh vLLM processes on one observed NVIDIA
A10 and Modal container. Each condition asked the same 18 questions over six
long excerpts and generated 247 output tokens. Answers matched within each
comparison pair. There are 18 unique questions, repeated across conditions.

### Prefix caching

![Median first-token and full-response latency with caching off and on, shown separately for both A10 rounds.](figures/01_cache_latency.png)

| Measurement | Round 1: cache off / on | Round 2: cache off / on |
|---|---:|---:|
| Median time to first token | 1032.46 / 504.65 ms | 820.42 / 528.23 ms |
| Median full-response latency | 1969.43 / 880.67 ms | 1630.07 / 868.27 ms |
| Output throughput | 41.16 / 63.76 tokens/s | 51.44 / 64.01 tokens/s |
| Newly computed prefill tokens | 24,154 / 8,186 | 24,154 / 8,186 |

Cache-on median request latency was 55.3% and 46.7% lower, and output throughput
was 54.9% and 24.5% higher. Each enabled run reused 15,968 input tokens: 66.11%
fewer newly computed prefill tokens. The counters quantify tokens reused;
GPU time is measured separately below.

![Output throughput and newly computed prefill tokens for each caching condition and round.](figures/02_cache_reuse.png)

Round 1 ran off/on; round 2 ran on/off with a different passage order. Both used
Poisson arrivals at 8 requests/s, concurrency cap 8, and budget 2048. No
inference warmup or document primer was sent. The cache-off baseline varied
between rounds, so each pair is reported separately.

[Cache report](inference-runs/filings/a10-study-01/summary.json)

### Scheduling budget

With caching off, increasing the batched-token budget from 2048 to 4096 raised
median TTFT by 7.5% and 6.0%. Output throughput increased by 3.4% and 0.3%, while
median full-response latency changed by less than 0.2% in either direction.
Both treatment orders were tested. This workload gives little reason to prefer
4096; it does not establish a generally optimal budget.

![Median first-token latency and output throughput at token budgets 2048 and 4096, with caching disabled.](figures/03_scheduling_budget.png)

### GPU diagnostic

A separate profiled off/on pair recorded 24,154 versus 8,186 context tokens in
execution annotations, matching the server's prefill counters. Summed kernel
duration fell from 4371.7 to 3276.6 ms, a 25.0% decrease. Kernel call count rose
from 38,466 to 60,396; count and duration measure different things.

This single diagnostic pair includes profiler overhead. It does not measure GPU
utilization, isolate prefill GPU time, or establish an unprofiled speedup.

![Summed GPU kernel duration decreased while kernel call count increased in the separate profiled caching pair.](figures/04_gpu_diagnostic.png)

[Profiling report](inference-runs/filings/a10-study-01/profiling-summary.json)

### Checks and limits

- All ten conditions used the same GPU UUID, container, cloud/region, memory,
  and driver. Each had a distinct engine process, zero prior completions,
  exactly 18 measured completions, and zero preemptions.
- Client/server mean latency gaps in the cache runs were 368–375 ms. Client
  timings include the network and streaming proxy; server histograms cover
  a different interval.
- Grouping three questions per excerpt favors reuse. Other orderings and
  document mixtures can produce different hit rates and timing changes.
- The 947–1990-token prompts fit below budget 2048. Scheduling here concerns
  aggregate concurrent work, rather than guaranteed splitting of one prompt.
- Two rounds do not establish statistical significance, answer quality,
  production capacity, or a cross-GPU/client improvement.

## Run and validate

Qwen3-4B-Instruct-2507 is pinned to a revision and served by vLLM 0.21.0 with
BF16, chunked prefill, a 4096-token context limit, and a 0.80 GPU memory target.
AIPerf 0.14.0 generates load and measures streaming responses. Endpoints require
Modal proxy authentication.

Use the [reproduction guide](docs/reproduction.md) for Windows setup and the
[filing runbook](docs/filing-workload.md) for the ten-condition suite. New
deployments request A10. An A10G assignment is allowed, but an entire set must
use the same exact observed model; A10 and A10G results cannot be mixed.

Recompute the cache report without a GPU or credentials:

```bash
python -m pip install -r requirements.txt
python -m bench.filing_bench summarize \
  --run-dir inference-runs/filings/a10-study-01 \
  --output /path/to/new-cache-report.json
```

[Validation](docs/validation.md) covers raw-result reconciliation and hardware
checks. [Profiling](docs/profiling.md) explains trace validation and its limits.

Regenerate the figures from the checked-in evidence, without inference:

```bash
python -m bench.filing_figures
```

## Repository structure

| Path | Responsibility |
|---|---|
| `bench/filing_workloads.py`, `bench/fixtures/filings.json` | Public excerpts, answer evidence, deterministic exports |
| `bench/aiperf_client.py`, `bench/filing_bench.py` | External client adapter, result validation, command interface |
| `bench/filing_session.py` | Explicit cache, scheduling, and profiling condition list |
| `bench/filing_analysis.py`, `bench/hardware.py` | Offline analysis and strict hardware checks |
| `bench/filing_figures.py`, `figures/` | Validated figure generation and PNG/SVG exports |
| `bench/server_session.py` | Engine lifecycle and streaming proxy |
| `modal_app.py`, `modal_session_app.py`, `server_config.py` | Direct/retained serving and shared settings |
| `inference-runs/filings/a10-study-01/` | Final validated evidence |
| `docs/`, `tests/` | Reproduction and regression checks |

Superseded studies, smoke tests, failed attempts, and generated diagnostics are
kept locally under the ignored `archive/` directory. Legacy helpers remain where
shared tooling and compatibility tests still use them. The old vLLM benchmark
entrypoint is archived; current collection uses AIPerf.
