# LLM Inference Optimization Lab

**Benchmarking and optimizing LLM inference performance with vLLM and Modal.**

This repository runs Qwen3-4B-Instruct-2507 with vLLM and measures inference latency and throughput under different serving configurations. A Python client records streaming responses; Prometheus counters and GPU traces help explain what happened inside the server.

There are two benchmark studies: a scheduling-budget comparison on NVIDIA L4 and a KV cache reuse comparison configured for NVIDIA A10. A separate A10 profiling capture examines GPU execution during shared-prefix requests. The three sets of evidence are kept distinct.

## Contents

- [Project Overview](#project-overview)
    - [Tech Stack](#tech-stack)
    - [System Architecture](#system-architecture)
    - [Repository Structure](#repository-structure)
- [L4 Scheduling Study](#l4-scheduling-study)
    - [Findings](#findings)
    - [Configuration](#configuration)
    - [Methodology](#methodology)
    - [Results](#results)
- [KV Cache Reuse (A10)](#kv-cache-reuse-a10)
    - [Experimental Design](#experimental-design)
    - [Cache Results](#cache-results)
    - [Server Timing Analysis](#server-timing-analysis)
    - [GPU Profiling Case Study](#gpu-profiling-case-study)
- [Reproduction and Validation](#reproduction-and-validation)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Conclusion](#conclusion)

## Project Overview

### Tech Stack

| Component | Technology |
|---|---|
| Model | Qwen3-4B-Instruct-2507 |
| Inference engine | vLLM 0.21.0 |
| GPU | NVIDIA A10 (KV cache reuse benchmark and profiling); NVIDIA L4 (scheduling study) |
| Infrastructure | Modal |
| API | OpenAI-compatible HTTP API |
| Benchmarking | Python, asyncio, httpx |
| Streaming | Server-Sent Events (SSE) |
| Analysis | NumPy, Python statistics |
| Results | JSON, CSV, Prometheus metrics |

The work concerns model serving and measurement. It does not include training, fine-tuning, quantization, or changes to model weights.

### System Architecture

![The Python benchmark client sends authenticated HTTPS requests to vLLM on Modal and receives an SSE stream. Client results and Prometheus snapshots feed offline analysis.](figures/system-architecture.svg)

Modal runs the vLLM server on a configured GPU and exposes an OpenAI-compatible `/v1/chat/completions` endpoint.

The Python client issues concurrent requests, reads streamed responses, and saves timing and throughput measurements for individual requests and batches. Access to the endpoint requires Modal proxy authentication.

### Repository Structure

```text
.
├── .github/           # CPU CI
├── bench/             # Benchmark and analysis tools
├── docs/              # Reproduction, validation, and profiling
├── figures/           # Scheduling figures and SVG generator
├── inference-runs/    # Cache and profiling evidence
├── metrics/           # Scheduling metric snapshots
├── results/           # Scheduling JSON/CSV results
├── tests/             # CPU tests
├── .gitattributes
├── .gitignore
├── modal_app.py        # Modal deployment
├── README.md
├── requirements.txt
└── server_config.py    # Server controls
```

<a id="historical-scheduling-l4"></a>

## L4 Scheduling Study

### Findings

- For 256-token prompts, output throughput rose from 28.20 to 194.74 tokens/s between concurrency 1 and 8. Individual requests became slower as concurrency increased.
- Eight concurrent 2048-token prompts often received their first tokens at different times, even though their input lengths were similar.
- Raising `max_num_batched_tokens` from 2048 to 4096 increased median TTFT by 14.04% for short prompts and 1.51% for long prompts in the 20-trial comparison.
- In a separate eight-request diagnostic, the server recorded an average of 778 ms in queue time and 891 ms in prefill-phase time per request, with no KV cache hits or KV-cache preemptions.

The larger scheduling budget did not help either measured L4 workload. The A10 cache benchmark and profiling capture test different behavior and should not be treated as additional runs of the scheduling experiment.

### Configuration

| Parameter | Value |
|---|---|
| GPU | L4 |
| Precision | BF16 |
| Maximum model length | 4096 tokens |
| GPU memory utilization target | 0.80 |
| Scheduling token budget | 2048 (control), 4096 (experiment) |
| Chunked prefill | Enabled |
| KV cache reuse | Enabled |
| vLLM maximum sequences | 256 (resolved default) |
| Modal concurrent inputs | 8 |

Modal's limit on concurrent inputs governs requests to the deployed function. vLLM's maximum-sequence setting is a separate limit inside the inference engine.

The A10 cache experiment also uses a 2048-token scheduling budget. It changes KV cache reuse while keeping the scheduling budget fixed.

### Methodology

#### Workloads

The L4 benchmark uses two deterministic synthetic workloads:

| Workload | Approximate input tokens | Maximum output tokens |
|---|---:|---:|
| Short | 256 | 128 |
| Long | 2048 | 128 |

The prompt generator uses seeded sequences of nature-related words to produce repeatable input lengths without an external dataset.

The text is deliberately artificial. It helps control prompt length, but says nothing about answer quality or performance on production traffic.

#### Metrics

The benchmark collects:

| Metric | Definition |
|---|---|
| **TTFT** | Client-observed time until the first nonempty generated-text streaming delta |
| **E2E latency** | Client-observed time from request start until response completion |
| **Output throughput** | Total generated output tokens divided by batch wall-clock duration |
| **Request throughput** | Successful requests divided by batch wall-clock duration |
| **Success rate** | Fraction of completed requests without recorded failures |

TTFT and E2E are measured at the client, so both include HTTP and network overhead as well as server time. Neither is a GPU kernel timing.

#### Experimental Controls

The benchmark framework uses:

- Deterministic prompt-generation seeds.
- Fixed model, GPU type, input lengths, and generation limits.
- Concurrent request batches created using `asyncio.gather()`.
- Initial and workload-specific warmup requests, excluded from measured results.
- Per-request failure recording and success-aware aggregation.
- JSON and CSV checkpointing.
- Separate server deployments for each scheduling-budget configuration.

Cold-start time is excluded from these steady-state measurements.

### Results

#### 1. Baseline: Concurrency vs. Performance

The baseline used five measured batches for each combination of short or long prompts and concurrency 1, 4, or 8.

![Baseline throughput vs concurrency](figures/01_baseline_throughput.svg)

| Workload | Concurrency | Median TTFT | Mean output throughput |
|---|---:|---:|---:|
| Short | 1 | 306.55 ms | 28.20 tok/s |
| Short | 4 | 437.36 ms | 105.34 tok/s |
| Short | 8 | 651.04 ms | 194.74 tok/s |
| Long | 1 | 561.40 ms | 25.62 tok/s |
| Long | 4 | 1406.14 ms | 78.42 tok/s |
| Long | 8 | 2099.93 ms | 120.04 tok/s |

![Baseline median TTFT vs concurrency](figures/02_baseline_ttft.svg)

Both workloads produced more output tokens per second at higher concurrency. TTFT rose too, particularly for 2048-token prompts.

The next experiment held concurrency at 8 and changed vLLM's scheduling token budget.

#### 2. Scheduling Optimization Hypothesis

`max_num_batched_tokens` limits the number of tokens scheduled in one vLLM iteration.

With chunked prefill, a long prompt can be processed across several iterations while decode work runs alongside it.

I tested whether raising that budget from 2048 to 4096 would let the scheduler do more prefill work per iteration and lower TTFT for concurrent long prompts.

There was a possible downside: giving prefill more room could interfere with decoding and overall batch efficiency.

The comparison used two server configurations:

- **Control:** `max_num_batched_tokens=2048`
- **Experiment A:** `max_num_batched_tokens=4096`

#### 3. A/B Experiment: 2048 vs. 4096

After a five-trial exploratory run, I repeated the comparison with 20 measured batches per workload at concurrency 8.

Both configurations completed 320 requests, for 640 successful measured requests in total.

##### Short prompts (256 tokens)

| Metric | Budget 2048 | Budget 4096 | Change |
|---|---:|---:|---:|
| TTFT p50 | 587.37 ms | 669.82 ms | +14.04% |
| TTFT p95 | 653.89 ms | 701.11 ms | +7.22% |
| E2E p50 | 5113.10 ms | 5168.82 ms | +1.09% |
| Mean output throughput | 198.11 tok/s | 197.01 tok/s | −0.56% |

##### Long prompts (2048 tokens)

| Metric | Budget 2048 | Budget 4096 | Change |
|---|---:|---:|---:|
| TTFT p50 | 2256.97 ms | 2291.16 ms | +1.51% |
| TTFT p95 | 2972.13 ms | 3058.97 ms | +2.92% |
| E2E p50 | 8442.66 ms | 8534.67 ms | +1.09% |
| Mean output throughput | 120.13 tok/s | 118.86 tok/s | −1.06% |

![Scheduling-budget TTFT comparison](figures/03_budget_ttft_delta.svg)

Raising the budget to 4096 did not reduce TTFT for long prompts. Median and p95 TTFT increased slightly, and mean output throughput fell by about 1%.

Short prompts fared worse as well, with a 14.04% increase in median TTFT in the 20-trial run.

These are differences between the recorded runs. The study does not establish statistical significance or show that 2048 is always the better setting.

#### 4. Investigating the TTFT Staircase

The long-prompt measurements also showed an unusual pattern within batches.

I sorted the eight TTFT values in each trial from fastest to slowest. Across the repeated trials, first-token arrivals often separated into distinct groups.

![Ranked long-prompt TTFT](figures/04_long_ttft_ranked.svg)

That pattern suggests requests were waiting for different amounts of scheduling or prefill work. Client timing alone cannot show the exact sequence of scheduler decisions.

I collected Prometheus counters around a separate eight-request batch to check queue time, prefill work, cache reuse, and preemptions.

##### Server-side diagnostic

For eight concurrent 2048-token prompts, the server counters gave these per-request means:

| Server-side measurement | Mean per request |
|---|---:|
| TTFT | 2142.88 ms |
| Queue time | 777.62 ms |
| Prefill-phase time | 891.12 ms |

The same diagnostic recorded:

- **16384 prompt tokens** were newly processed across eight requests.
- **Zero KV cache hits** were recorded during the diagnostic batch.
- **Zero KV-cache preemptions** were recorded.
- A separate repeated-prompt diagnostic recorded 16 cached prompt tokens across two completed requests, providing evidence that KV cache reuse was functional.

Queue time and prefill time were both substantial, making them plausible contributors to the staggered arrivals.

The counters are aggregate measurements, however. They cannot reconstruct individual scheduling iterations or identify the exact effect of chunked prefill.

The calculation uses [metrics-before-long.txt](metrics/metrics-before-long.txt) and [metrics-after-long.txt](metrics/metrics-after-long.txt), which have matching metric creation timestamps. Subtract the before counters from the after counters. For latency, divide each sum delta by the increase of eight completed requests and multiply by 1000. The results are 2142.88 ms TTFT, 777.62 ms queue time, and 891.12 ms prefill time. The deltas also show 16384 newly processed prompt tokens and zero cache hits or preemptions.

## KV Cache Reuse (A10)

This study measures reuse of the model's key-value (KV) cache for shared prompt prefixes.

### Experimental Design

What changes when requests reuse most of a document, and how does that compare with requests whose prefixes are unique?

The experiment used four fresh server sessions in two paired rounds. Round 1 tested cache-off followed by cache-on with seed 42; round 2 reversed the order with seed 43. Each treatment measured 32 requests in four scenarios, giving 512 measured requests overall. Warmup and prefix priming were excluded.

Each prompt targeted 2048 tokens after chat templating, with a 128-token output cap and normal EOS behavior. The A10 deployment used BF16, a 4096-token context limit, and a 2048-token scheduling budget. Shared-document scenarios aimed for roughly 90% common input tokens. These are controlled document fixtures, not sampled production requests.

### Cache Results

Each percentage is the cache-on change relative to cache-off in the same round. Negative latency changes indicate faster responses.

| Round | Prefix | Concurrency | Median TTFT change | Median E2E change |
|---|---|---:|---:|---:|
| 1 | Unique | 1 | +6.8% | +2.5% |
| 1 | Shared | 1 | −22.8% | −3.9% |
| 1 | Unique | 8 | +3.8% | +2.8% |
| 1 | Shared | 8 | −56.8% | −33.0% |
| 2 | Unique | 1 | −26.8% | −5.6% |
| 2 | Shared | 1 | −63.7% | −13.6% |
| 2 | Unique | 8 | −5.2% | −1.6% |
| 2 | Shared | 8 | −76.8% | −38.8% |

In shared-prefix scenarios with caching enabled, token cache-hit rates were approximately 89.1%. Newly computed prefill tokens fell from about 65,535 to 7,167 per measured scenario. The unique-prefix scenarios had zero cache hits and no reduction in prefill-token totals. No measured requests failed, and the server recorded no KV-cache preemptions.

![Cache-study latency by round, prefix scenario, and concurrency](inference-runs/cache-study-live-01/comparison/01_cache_latency.png)

[Comparison JSON](inference-runs/cache-study-live-01/comparison/comparison.json) · [Comparison CSV](inference-runs/cache-study-live-01/comparison/comparison.csv) · [Raw experiment artifacts](inference-runs/cache-study-live-01/)

Shared-prefix latency fell in the same windows that recorded cache hits and less prefill computation, but the size of the improvement differed markedly between rounds. Unique-prefix latency changed too, despite having no cache hits. That makes session variability an important part of the result. The two paired rounds are exploratory, and requests within a session do not count as independent replications; I do not report a pooled speedup or confidence interval. Client latency includes network overhead, and the throughput calculation includes checkpoint overhead. GPU identity and package versions were deployment settings rather than independently recorded runtime identities. The client worktrees were dirty, so matching Git revisions alone cannot establish that uncommitted code was identical.

### Server Timing Analysis

Prometheus snapshots from the same measurement windows include queue, prefill, decode, and time-per-output-token (TPOT) histograms. Each mean below is based on 32 requests, excluding warmup and priming. The values run from cache-off to cache-on within each round.

| Round | Shared-prefix concurrency | Mean queue (ms) | Mean prefill (ms) | Mean decode (ms) | Mean TPOT (ms/token) |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | <0.1 → <0.1 | 254.8 → 39.6 | 2236.4 → 2260.1 | 19.59 → 19.69 |
| 2 | 1 | <0.1 → <0.1 | 254.8 → 43.8 | 2221.9 → 2219.4 | 19.59 → 19.56 |
| 1 | 8 | 515.3 → <0.1 | 684.5 → 166.2 | 3409.7 → 2642.6 | 30.87 → 23.58 |
| 2 | 8 | 512.4 → <0.1 | 679.6 → 170.1 | 3785.6 → 3022.8 | 29.90 → 23.80 |

![Server timing means for both rounds and all prefix/concurrency scenarios](inference-runs/cache-study-live-01/comparison/03_server_timings.png)

At concurrency 1, caching cut mean shared-prefix prefill time by roughly 83% to 84%, while decode time and TPOT barely changed. Decode still took more than two seconds, which helps explain why the E2E gain was smaller than the TTFT gain. At concurrency 8, queue time also dropped from about 512 to 515 ms to below 0.1 ms; decode means and TPOT were lower. Less prefill work may have eased contention, although these measurements do not isolate GPU execution or prove a particular scheduling mechanism.

Unique-prefix requests had no cache hits, and their mean prefill time was unchanged or higher with caching enabled, even in windows where client median TTFT improved. That is another sign of session variability. Server histogram means are not interchangeable with client medians and do not decompose client E2E latency exactly. TPOT is averaged over requests, and decode duration also depends on output length. The profiling capture below provides a separate view of GPU activity.

### GPU Profiling Case Study

For the GPU case study, I captured one cache-off and one cache-on batch of the same eight shared-prefix requests at concurrency 8, using fresh server processes. Both worker traces identify the device as NVIDIA A10. SHA-256 receipts verify the downloaded traces, and the saved counters agree with the request and cache measurements.

| Diagnostic observation | Cache off | Cache on |
|---|---:|---:|
| Newly computed prefill / annotated context tokens | 16,384 | 1,792 |
| Host iterations containing context work | 9 | 4 |
| GPU kernel events | 70,472 | 72,663 |
| Summed GPU kernel duration | 5,188.9 ms | 3,328.7 ms |
| Union of GPU kernel intervals | 5,184.8 ms | 3,324.4 ms |
| First-to-last GPU kernel span | 5,224.8 ms | 3,363.2 ms |
| Generated output tokens | 879 | 882 |

![GPU kernel activity and host execution scopes for the diagnostic profiling pair](inference-runs/profiling/comparison/01_gpu_timeline.png)

With caching enabled, 89.1% of the input tokens were reused. The host trace showed one context-only iteration and three mixed context/generation iterations, versus one context-only and eight mixed iterations with caching disabled. The annotated context-token counts agree exactly with the new-prefill counters. These are host iterations, including chunked prefill, not request counts.

The kernel table shows a change in execution mix. For example, the large-tile `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8` kernel fell from 864 calls / 1,410.4 ms to 72 calls / 62.1 ms. Meanwhile, the `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` kernel increased from 9,000 calls / 1,311.3 ms to 9,432 calls / 1,373.6 ms. Lower total kernel duration alongside a higher overall kernel count shows why counting launches alone does not characterize GPU work. The observations are consistent with reduced prefill computation changing the kernel mix.

CPU host scopes and asynchronous GPU work do not have identical boundaries. The analysis therefore keeps them separate rather than assigning GPU phase durations by timestamp overlap. Gaps shorter than 0.5 ms are merged only in the displayed timeline; the summary retains exact duration totals. Neither kernel-duration sums nor their interval union measures SM utilization. This single profiled batch per treatment had slightly different output lengths and a fixed off-then-on order. It is diagnostic evidence, not another benchmark speedup estimate; the 512-request comparison is unchanged.

[Profiling summary](inference-runs/profiling/comparison/summary.json) · [Full kernel names and durations](inference-runs/profiling/comparison/kernels.csv) · [Execution annotations](inference-runs/profiling/comparison/annotations.csv) · [Reproduce the offline analysis](docs/profiling.md#offline-analysis)

## Reproduction and Validation

- [Reproduce the experiments and inspect saved evidence](docs/reproduction.md)
- [Validate the tooling and saved results offline](docs/validation.md)
- [Capture and analyze GPU traces](docs/profiling.md)

## Limitations

The experiments have some practical limits:

- Only Qwen3-4B on L4 and A10 was tested, using selected settings and synthetic prompts. The findings do not describe production traffic.
- The studies have few independent repetitions. Fixed execution order, dirty worktrees, and deployment settings that were not independently confirmed at runtime limit the strength of the comparisons.
- Client latency includes network time, and cache-study throughput includes time spent checkpointing results.
- Profiling covers one shared-prefix pair and adds overhead. Server phase averages and CPU annotations do not measure GPU phase duration or utilization.
- Sustainable request capacity, latency-target attainment, and startup or idle serving costs were not measured.
- Model response quality was not evaluated.

## Future Work

Possible follow-ups:

- Try other model and GPU combinations, scheduling settings, prefix-sharing patterns, and realistic mixtures of prompt lengths and request arrivals.
- Repeat fresh comparisons in different orders, using clean committed code and recorded runtime GPU/software details. Report variation between independent sessions.
- Measure checkpoint cost separately and distinguish client/network time from server execution.
- Profile unique-prefix and long-output requests, then examine scheduling, KV-cache pressure, and GPU utilization.
- Measure how many requests can meet latency targets, how many tokens each GPU-hour produces, and the serving costs of startup and idle time.
- Check response quality when comparing models, precision settings, or generation parameters.

## Conclusion

On the L4, increasing the scheduling budget from 2048 to 4096 did not help either tested workload. On the A10, shared-prefix requests showed real cache reuse, less prefill computation, and lower latency, though the size of the benefit varied across sessions. The profiling pair adds evidence about the GPU work avoided when cached prefixes are reused. These findings remain limited to the measured configurations and workloads.