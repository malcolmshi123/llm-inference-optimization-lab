# LLM Inference Optimization Lab

**Measuring LLM serving performance with vLLM, Modal, and AIPerf.**

This repository runs Qwen3-4B-Instruct-2507 with vLLM and measures latency and
throughput while answering questions about public SEC filings. AIPerf generates
request traffic and records streamed responses. Prometheus counters and GPU
traces help explain the serving behavior.

The current study compares scheduling budgets and KV cache reuse on one NVIDIA
A10. A separate profiling pair examines GPU execution with caching off and on.
All ten conditions ran in the same Modal container, each with a fresh vLLM
process. The study completed 180 requests using 18 questions repeated across
conditions.

## Contents

- [Project overview](#project-overview)
  - [Tech stack](#tech-stack)
  - [System architecture](#system-architecture)
  - [Repository structure](#repository-structure)
- [A10 scheduling study](#a10-scheduling-study)
  - [Findings](#findings)
  - [Configuration](#configuration)
  - [Methodology](#methodology)
  - [Results](#results)
- [KV cache reuse (A10)](#kv-cache-reuse-a10)
  - [Experimental design](#experimental-design)
  - [Cache results](#cache-results)
  - [Server timing analysis](#server-timing-analysis)
  - [GPU profiling case study](#gpu-profiling-case-study)
- [Reproduction and validation](#reproduction-and-validation)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Conclusion](#conclusion)

## Project overview

### Tech stack

| Component | Technology |
|---|---|
| Model | Qwen3-4B-Instruct-2507, pinned to a model revision |
| Inference engine | vLLM 0.21.0 |
| GPU | NVIDIA A10, confirmed at runtime across all ten conditions |
| Infrastructure | Modal |
| API | OpenAI-compatible HTTP API with Modal proxy authentication |
| Benchmarking | AIPerf 0.14.0 with a Python runner |
| Streaming | Server-Sent Events (SSE) through an ASGI proxy |
| Analysis | Python, Prometheus counter deltas, PyTorch Profiler traces, Matplotlib |
| Client environment | Native Windows Git Bash |
| Evidence | Raw AIPerf exports, JSON run records, Prometheus snapshots, compressed worker traces |

The client sends HTTP requests to Modal. It needs no local GPU, PyTorch, vLLM
installation, or WSL. The project tests serving configurations with fixed model
weights.

### System architecture

![AIPerf sends authenticated streaming requests from Windows to vLLM on Modal A10. Client results, Prometheus snapshots, and separate GPU traces feed offline analysis.](figures/system-architecture.svg)

The Python runner configures each fresh vLLM process through the Modal SDK while
retaining the GPU container. AIPerf sends requests to `/v1/chat/completions`
through the authenticated streaming proxy. The runner saves client results and
server snapshots for validation; profiling runs also produce worker traces.

### Repository structure

```text
.
├── .github/                   # CPU CI
├── bench/                     # Workloads, AIPerf adapter, collection, and analysis
│   └── fixtures/filings.json   # Public excerpts, questions, and answer evidence
├── docs/                      # Reproduction, validation, and profiling
├── figures/                   # Current charts and architecture diagram
├── inference-runs/
│   └── filings/a10-study-01/   # Validated ten-condition study and raw evidence
├── tests/                     # CPU regression tests and checked-in fixtures
├── modal_app.py               # Direct deployment for individual runs
├── modal_session_app.py       # Retained-container deployment for comparisons
├── requirements.txt           # Export, deployment, and offline analysis
├── requirements-benchmark.txt # Base requirements plus AIPerf
└── server_config.py           # Shared model and serving settings
```

`bench/filing_workloads.py` exports prompts, `bench/filing_session.py` collects
the study, and `bench/filing_analysis.py` validates the evidence.
`bench/filing_figures.py` regenerates the charts. Superseded studies, smoke
tests, failed attempts, and generated diagnostics are retained locally in the
ignored `archive/` directory. Shared legacy helpers remain where compatibility
tests still use them.

## A10 scheduling study

### Findings

- Increasing `max_num_batched_tokens` from 2048 to 4096 raised median time to
  first token by 7.5% in round 1 and 6.0% in round 2.
- Output throughput rose by 3.4% and 0.3%. Median full-response latency changed
  by less than 0.2% in either direction.
- Both treatment orders were tested with prefix caching disabled. Every
  condition completed 18 requests and generated 247 output tokens. Generated
  responses matched within each comparison pair.

For this workload, the small throughput changes give little reason to accept
the higher first-token latency of budget 4096. Two rounds do not establish a
generally optimal setting.

### Configuration

| Parameter | Value |
|---|---|
| Observed GPU | NVIDIA A10, 23,028 MiB, driver 620.70.06 |
| Model | `Qwen/Qwen3-4B-Instruct-2507` |
| Model revision | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Precision | BF16 |
| Maximum model length | 4096 tokens |
| GPU memory utilization target | 0.80 |
| Scheduling token budget | 2048 (control), 4096 (comparison) |
| Chunked prefill | Enabled |
| Prefix caching | Disabled for scheduling comparisons |
| Arrival process | Poisson, 8 requests/s, seed 42 |
| Client concurrency cap | 8 |
| Modal concurrent inputs | 8 |
| Output limit | 128 tokens per request, normal EOS stopping |
| Sampling temperature | 0 |

The client concurrency cap and Modal input limit are separate from vLLM's
internal sequence and token-budget controls. The 0.80 setting is a memory
allocation target, not a measured GPU utilization percentage.

### Methodology

#### Workloads

The measured workload contains six long excerpts from Apple, Alphabet, and
Microsoft FY2024/FY2025 10-K filings. Each excerpt has three AI-authored questions
curated against supporting answer evidence, giving 18 unique questions.

| Workload property | Value |
|---|---|
| Public filings | 6 |
| Long excerpts used per condition | 6 |
| Questions per excerpt | 3 |
| Requests per condition | 18 |
| Input length after chat templating | 947 to 1990 tokens |
| Actual output across each condition | 247 tokens |

Excerpts end at document section boundaries. Prompts contain no random IDs,
padding, repeated filler, or imposed overlap percentage. Each question follows
its document excerpt, so questions about the same excerpt can share a prefix.

AIPerf simulates request arrivals. The public documents provide realistic
content, but the questions and traffic are a controlled workload. Supporting
answer evidence records where an answer can be found; it does not validate the
model's answer quality. The [filing runbook](docs/filing-workload.md) describes
source provenance and prompt export.

#### Metrics

| Metric | Definition |
|---|---|
| Time to first token (TTFT) | AIPerf's client-observed first-token latency |
| Full-response latency | AIPerf TTFT plus full decode duration |
| Output throughput | Generated output tokens per second over AIPerf's aggregate observation window |
| Newly computed prefill tokens | Increase in the server's newly processed prompt-token counter |
| Token cache-hit rate | Reused prefix tokens divided by queried prefix tokens when caching is enabled |
| Summed kernel duration | Sum of GPU kernel event durations in a separate profiling trace |

Client timings include network and proxy overhead. Server histogram means cover
different timing boundaries, and kernel durations describe a separate profiled
execution. AIPerf's `request_latency` ends at the last content chunk; the
full-response metric here includes the full decode duration.

#### Experimental controls

The complete study contains four caching conditions, four scheduling conditions,
and two profiling conditions. Each starts a fresh engine with zero prior
completions. No inference warmup or document primer is sent. Deployment startup,
health probes, and trace download sit outside the request timing window.

All ten conditions used the same observed GPU model, UUID, memory, driver,
container, cloud, and region. Validation also checks distinct engine processes,
workload hashes, raw requests, completion counts, and client settings. Each
condition recorded exactly 18 completions and zero KV-cache preemptions.

Scheduling round 1 ran budget 2048 followed by 4096; round 2 reversed that order.
Passage-order seeds were 42 and 43, respectively. Questions stayed grouped by
excerpt and retained their order within each excerpt. Model settings, request
rate, and concurrency stayed fixed.

### Results

#### Scheduling hypothesis

`max_num_batched_tokens` limits the tokens vLLM schedules in one iteration.
With chunked prefill enabled, increasing this budget can let the engine process
more prefill work alongside decoding. I tested whether budget 4096 would reduce
first-token latency for concurrent filing questions.

Every individual prompt fits below budget 2048, so this comparison concerns the
combined work of concurrent requests. It does not guarantee that one prompt
will be split across scheduling iterations.

#### A/B comparison: 2048 vs. 4096

The four scheduling conditions completed 72 requests. Each row compares 4096
with 2048 within the same round, regardless of collection order.

| Round | Metric | Budget 2048 | Budget 4096 | Change |
|---|---|---:|---:|---:|
| 1 | Median TTFT | 852.06 ms | 916.27 ms | +7.54% |
| 1 | Median full-response latency | 1765.36 ms | 1766.89 ms | +0.09% |
| 1 | Output throughput | 48.47 tokens/s | 50.13 tokens/s | +3.42% |
| 2 | Median TTFT | 862.61 ms | 914.17 ms | +5.98% |
| 2 | Median full-response latency | 1657.58 ms | 1655.68 ms | -0.11% |
| 2 | Output throughput | 49.90 tokens/s | 50.06 tokens/s | +0.33% |

![Median first-token latency and output throughput at token budgets 2048 and 4096, with caching disabled.](figures/03_scheduling_budget.png)

The larger budget increased median TTFT in both orders, while full-response
latency barely changed. Throughput improved more in round 1 than round 2.
These measurements do not identify the scheduler decisions or kernel activity
responsible for the differences.

## KV cache reuse (A10)

### Experimental design

Several questions about one filing excerpt reuse the same document prefix.
The cache experiment tests how enabling prefix caching changes latency,
throughput, and the number of input tokens the server processes again.

Four unprofiled conditions completed 72 requests. Round 1 ran cache off followed
by on with passage-order seed 42. Round 2 ran on followed by off with seed 43.
Both used budget 2048, Poisson arrivals at 8 requests/s, and concurrency cap 8.
Each fresh engine received the same 18 questions without prior cache priming.

The model generated 247 output tokens per condition, with identical responses
within each off/on pair. This holds generated content constant for the
comparison; answer correctness was not evaluated.

### Cache results

| Measurement | Round 1: cache off / on | Round 2: cache off / on |
|---|---:|---:|
| Median TTFT | 1032.46 / 504.65 ms | 820.42 / 528.23 ms |
| Median full-response latency | 1969.43 / 880.67 ms | 1630.07 / 868.27 ms |
| Output throughput | 41.16 / 63.76 tokens/s | 51.44 / 64.01 tokens/s |
| Newly computed prefill tokens | 24,154 / 8,186 | 24,154 / 8,186 |

![Median first-token and full-response latency with caching off and on, shown separately for both A10 rounds.](figures/01_cache_latency.png)

Enabling caching lowered median TTFT by 51.1% and 35.6%, and median
full-response latency by 55.3% and 46.7%. Output throughput increased by 54.9%
and 24.5%. The cache-off baseline varied between rounds, so the pairs remain
separate.

Each enabled condition reused 15,968 of 24,154 input tokens, a 66.11% token
cache-hit rate. Newly computed prefill tokens fell to 8,186. This measures tokens
reused, not a percentage reduction in GPU computation time.

![Output throughput and newly computed prefill tokens for each caching condition and round.](figures/02_cache_reuse.png)

### Server timing analysis

Prometheus snapshots bracket each invocation. The runner reconciles counter
deltas with the 18 completed requests and confirms the server is idle at both
boundaries. Cache-enabled runs recorded prefix hits and fewer newly processed
tokens in the same windows as the client latency reductions.

| Round | Cache | Server mean TTFT | Server mean response latency | Client minus server mean response latency |
|---|---|---:|---:|---:|
| 1 | Off | 700.77 ms | 1421.70 ms | 373.14 ms |
| 1 | On | 154.88 ms | 526.88 ms | 374.78 ms |
| 2 | Off | 515.40 ms | 1238.33 ms | 368.45 ms |
| 2 | On | 171.88 ms | 560.04 ms | 369.87 ms |

The client/server mean response-latency gaps were about 368 to 375 ms. Client
measurements include network and streaming-proxy overhead, while the server
histograms cover a different interval. The gap does not isolate the cost of the
proxy or network, and server means cannot be subtracted from client medians to
decompose a request.

### GPU profiling case study

A separate cache-off/on pair captured GPU execution for the same 18 requests,
using fresh engines in the retained A10 container. Both conditions used budget
2048 and generated the same responses, totaling 247 output tokens each. Trace
hashes and execution annotations are checked against saved requests, runtime
hardware, and server counters.

| Diagnostic observation | Cache off | Cache on |
|---|---:|---:|
| Newly computed prefill / annotated context tokens | 24,154 | 8,186 |
| GPU kernel events | 38,466 | 60,396 |
| Summed GPU kernel duration | 4371.7 ms | 3276.6 ms |
| Union of GPU kernel intervals | 4369.7 ms | 3273.2 ms |
| First-to-last GPU kernel span | 4533.4 ms | 3340.7 ms |
| Generated output tokens | 247 | 247 |

![Summed GPU kernel duration and kernel call count in the separate profiled caching pair.](figures/04_gpu_diagnostic.png)

Summed kernel duration decreased by 25.0%, even though kernel call count rose.
The trace annotations recorded 24,154 context tokens with caching off and 8,186
with caching on, matching the newly computed prefill counters exactly.

Kernel counts and durations describe different aspects of execution. Summed
duration can include overlapping kernels; the interval union counts overlapping
time once, and the first-to-last span includes gaps. None measures SM
utilization or isolates prefill GPU time. This single profiled pair includes
profiler overhead and is kept separate from the unprofiled latency and
throughput comparisons.

## Reproduction and validation

- [Set up native Windows Git Bash and Modal authentication](docs/reproduction.md)
- [Export the filing workload and collect all ten conditions](docs/filing-workload.md)
- [Validate raw results, server counters, and hardware identity](docs/validation.md)
- [Capture and analyze GPU traces](docs/profiling.md)

New deployments request A10. An initial A10G assignment is also accepted, but
every condition in a set must use the same exact observed model, GPU UUID,
memory, driver, container, cloud, and region. A10 and A10G results cannot be
mixed. Stop the Modal app after collection, as described in the runbook.

Recompute the cache report without a GPU or credentials:

```bash
python -m pip install -r requirements.txt
python -m bench.filing_bench summarize \
  --run-dir inference-runs/filings/a10-study-01 \
  --output /path/to/new-cache-report.json
```

Regenerate all four charts from the checked-in evidence, without inference:

```bash
python -m bench.filing_figures
```

The figure command revalidates raw results, counters, hardware, and profiling
traces before replacing the generated PNG/SVG files. Full benchmark collection
requires `requirements-benchmark.txt`; offline analysis needs only
`requirements.txt`. The checked-in excerpts are sufficient for reproduction;
the original PDFs and PDF parser are optional verification inputs.

## Limitations

- The study covers one model on one A10 with selected excerpts, AI-authored
  questions, and simulated arrivals. It does not measure production traffic or
  sustainable service capacity.
- There are two paired rounds per unprofiled comparison. Requests within one
  condition are not independent experiment replications, and the study does
  not establish statistical significance.
- Grouping three questions per excerpt favors prefix reuse. Other document
  mixtures and request orders can produce different cache-hit rates. The
  current study has no separate unique-prefix control.
- Actual outputs were short, totaling 247 tokens per condition. Longer
  responses could change the balance between prefill and decoding work.
- Client latency includes network and proxy overhead. Aggregate server
  histograms do not explain individual scheduling decisions.
- Profiling adds overhead and covers one off/on pair. It does not isolate
  prefill GPU time or measure GPU utilization.
- Answer accuracy, startup and idle serving costs, and latency-target attainment
  were not evaluated. Archived L4 and older-client studies are separate cohorts
  and support no cross-GPU or cross-client speedup claim.

## Future work

Possible follow-ups include more independent rounds, varied document mixtures
and request orderings, and workloads with longer responses. A response-quality
evaluation would help check whether the serving task produces useful answers.
Testing several arrival rates against a latency target would also help estimate
the capacity and cost of a document Q&A service.

## Conclusion

On this A10 filing workload, budget 4096 increased median TTFT in both rounds
and offered little throughput benefit. Prefix caching reused 66.11% of input
tokens and reduced median first-token and full-response latency in both rounds,
with the size of the improvement varying between them. The separate profiling
pair recorded 25.0% lower summed kernel duration while processing fewer context
tokens. These findings apply to the measured workload and configurations.
