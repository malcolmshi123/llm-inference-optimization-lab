# Reproduction and validation

Run the commands from the repository root.

## Saved Evidence

The saved [cache-study artifacts](../inference-runs/cache-study-live-01/) and [profiling artifacts](../inference-runs/profiling/) include workloads, request outcomes, startup logs, raw metrics, and analysis outputs. The profiling files also include compressed traces and download-verification receipts.

The L4 scheduling study datasets, in run-filename order, are:

| File | Description |
|---|---|
| [results/20261019_014825.json](../results/20261019_014825.json) | 5 batches per workload at concurrency 1, 4, and 8; 30 batches and 130 successful requests. Scheduling budget is not recorded in this older file. Sources figures 01 and 02. |
| [results/20261019_024946.json](../results/20261019_024946.json) | 20 batches per workload at concurrency 8, recorded budget 2048; 40 batches and 320 successful requests. Sources figures 03 and 04. |
| [results/20261019_030158.json](../results/20261019_030158.json) | 20 batches per workload at concurrency 8, recorded budget 4096; 40 batches and 320 successful requests. Sources figures 03 and 04. |

Every timestamped JSON has a matching CSV request export, and the exported CSV fields agree with the JSON records. The older baseline CSV has no scheduling-budget column; the two A/B exports do. Analysis uses JSON because it retains batch structure and complete request data.

The retained diagnostic snapshots have the following roles:

| Files | Role and interpretation |
|---|---|
| [metrics/metrics-before-long.txt](../metrics/metrics-before-long.txt), [metrics/metrics-after-long.txt](../metrics/metrics-after-long.txt) | Paired cumulative counters supporting the README's eight-request diagnostic. Keep both snapshots to preserve the subtraction baseline. |
| [metrics/metrics-repeated.txt](../metrics/metrics-repeated.txt) | Two completed requests, 38 prompt tokens, and 16 cached prompt tokens. Supports the separate cache-functionality observation. The exact request payloads and replay command are not committed. |

These snapshots support the reported counter calculations, although the original diagnostic requests and snapshot-capture procedure cannot be replayed from a committed script. They are separate from the timestamped client benchmark runs.

## Validate saved results

Follow the [validation runbook](validation.md) for CPU tests, the pinned tokenizer check, and offline checks of the saved cache and profiling results. The [CPU tests workflow](../.github/workflows/tests.yml) runs on pushes and pull requests.

## Reproducing the Experiments

Start with the shared setup, then follow the L4 scheduling, A10 cache, or A10 profiling procedure. The runners and output formats differ, so the numbered steps restart for each procedure.

### Shared Setup

The following setup applies to all live procedures. Offline tests and analysis of saved data do not require an active GPU deployment.

#### Prerequisites

- Python 3.11 or a compatible local Python environment.
- A Modal account with GPU access and configured credentials.

The GPU-side environment is built separately through `modal_app.py`, which installs vLLM 0.21.0.

#### Install Local Dependencies

```bash
git clone https://github.com/malcolmshi123/llm-inference-optimization-lab.git
cd llm-inference-optimization-lab

python -m venv .venv
source .venv/Scripts/activate

python -m pip install -r requirements.txt
python -m modal setup
```

The activation command is for Git Bash on Windows. Use your shell's usual virtual-environment activation command elsewhere.

#### Server Defaults

`server_config.py` pins the model and tokenizer revision and explicitly enables chunked prefill. Its defaults are A10, BF16, a 4096-token context, a 0.80 GPU memory target, and a 2048-token scheduling budget. Invalid settings fail before deployment, and the startup log prints the server command.

#### Endpoint and Authentication

Once your chosen procedure prints its deployed endpoint, set the client environment before sending requests:

```bash
export VLLM_BASE_URL="<your-modal-endpoint>"
export MODAL_PROXY_KEY="<your-proxy-key>"
export MODAL_PROXY_SECRET="<your-proxy-secret>"
```

`VLLM_BASE_URL` should be the endpoint root, without a trailing `/v1`.

Do not commit authentication credentials to version control.

<a id="historical-scheduling-procedure-l4"></a>

### L4 Scheduling Study Procedure

Use `bench.async_client` to compare scheduling budgets of 2048 and 4096. This procedure is separate from the cache experiment. The last two steps analyze committed L4 data offline.

#### 1. Select L4 and Deploy the Scheduling Configuration

Set `GPU_TYPE` to `"L4"` in `server_config.py` before deploying to match the L4 scheduling study's hardware. Leaving the A10 default produces a new A10 scheduling experiment. Keep profiling disabled for these benchmark runs.

Deploy the 2048-token control with KV cache reuse enabled:

```bash
INFERENCE_LAB_PREFIX_CACHING=true \
INFERENCE_LAB_MAX_NUM_BATCHED_TOKENS=2048 \
python -m modal deploy modal_app.py
```

The deployment prints its endpoint. Complete [Endpoint and Authentication](#endpoint-and-authentication) before the smoke test. Deployment variables configure the server; client arguments only record metadata.

#### 2. Smoke Test the Scheduling Endpoint

```bash
python -m bench.client
```

This sends one streaming request and reports client-observed latency.

#### 3. Run the Scheduling Benchmarks

For the 2048-token scheduling-budget configuration:

```bash
python -m bench.async_client \
  --concurrency 8 \
  --trials 20 \
  --max-num-batched-tokens 2048
```

For the 4096-token configuration, first redeploy with `INFERENCE_LAB_MAX_NUM_BATCHED_TOKENS=4096`, then run:

```bash
python -m bench.async_client \
  --concurrency 8 \
  --trials 20 \
  --max-num-batched-tokens 4096
```

The client flag `--max-num-batched-tokens` labels the results. To change the server's scheduling budget, redeploy with the corresponding server environment variable.

Results are written to timestamped JSON and CSV files in `results/`.

#### 4. Compare Saved Scheduling Results

The command below reads the committed L4 results. To compare newly collected runs, substitute their timestamped JSON paths.

```bash
python -m bench.compare_batches \
  results/20261019_024946.json \
  results/20261019_030158.json
```

`bench.compare_batches` validates the saved data, calculates latency percentiles and mean throughput, reports percentage differences, and examines within-batch TTFT gaps. `bench.batch_results` handles JSON/CSV persistence.

Metric analysis uses the pinned [vLLM metric definitions](https://docs.vllm.ai/en/v0.21.0/usage/metrics/) and saved snapshots. Reproduce the existing eight-request diagnostic offline:

```bash
python -m bench.cache_metrics metrics/metrics-before-long.txt metrics/metrics-after-long.txt
```

This L4 scheduling study diagnostic reports 16,384 prefix queries, zero hits, 16,384 newly computed prefill tokens, and zero preemptions. Missing counters remain unavailable. Counter resets, changed process identities, and incompatible labels are rejected.

#### 5. Regenerate L4 Scheduling Study Figures

```bash
python figures/generate_figures.py
```

This standard-library generator reads the three primary benchmark JSON files in [Saved Evidence](#saved-evidence) and writes the four SVG figures used in the README. It runs offline. The PNGs are convenience exports and are not regenerated by this command.

### KV Cache Reuse Procedure (A10)

The document/Q&A cache experiment used two paired rounds on a deployment configured for NVIDIA A10. Its measurements and limitations are described under [Cache Results](../README.md#cache-results). The L4 scheduling results are separate.

Use `GPU_TYPE = "A10"` in `server_config.py` (the default) if you changed it to L4 for scheduling. This procedure uses saved manifests and fresh treatment servers through `bench.cache_study`, not the scheduling benchmark runner.

#### 1. Prepare the Cache Workloads

Prepare two saved workloads, with 32 requests per scenario and different seeds between rounds:

```bash
python -m bench.cache_study prepare --seed 42 --count 32 --output workloads/cache-round-1.json
python -m bench.cache_study prepare --seed 43 --count 32 --output workloads/cache-round-2.json
```

Each manifest contains unique-prefix and roughly 90% shared-prefix scenarios at concurrency 1 and 8. Inputs target 2048 tokens within 5% after chat templating, and outputs are capped at 128 tokens with normal EOS behavior. These readable document fixtures are controlled workloads, not production traffic. Use `--count 1` for a preliminary replay or `--count 8` for a small batch check. The count applies separately to each scenario.

#### 2. Run Four Fresh Cache Treatments

Start a fresh server with caching disabled and the scheduling budget set to 2048. Copy the actual `Starting vLLM server with command:` line from the Modal logs into `logs/cache-off.txt`. The runner checks this startup evidence; a locally constructed command is not equivalent.

```bash
python -m bench.cache_study run \
  --manifest workloads/cache-round-1.json \
  --expected-prefix-caching off \
  --server-log logs/cache-off.txt \
  --output-dir results/cache-study/round-1-off
```

The runner checks the cache flag and memory target through `/metrics`, issues eight unrelated warmup requests, primes shared prefixes, then captures counters around the measured batches. Both cache settings receive the same primers. The log confirms the launched command, but GPU identity and installed server versions remain declared settings rather than independently measured runtime details.

For each window, the `vllm:request_success_total` counter deltas, grouped by `finished_reason`, must agree with successful requests recorded by the client. Missing counters, incorrect counts or finish reasons, and unexpected completions such as aborts cause validation to fail. Matching aggregate totals still cannot identify individual requests.

The session order is round 1 off then on, followed by round 2 on then off. Use the same manifest within a round. For sessions after the first, `--previous-run` points to the prior `run.json` so the runner can reject a reused server process. Stop and redeploy between sessions; an expected-cache argument does not reconfigure the server.

Each treatment directory stores `workload.json`, `run.json`, `requests.csv`, `server.log`, and raw `.prom` snapshots. Warmup and priming are separate from measured requests. If a run stops early, its checkpoints retain completed batches and errors, but the partial run must not be treated as a full comparison. Restart it with a fresh server and output directory.

#### 3. Compare the Cache Treatments

After completing all four fresh treatment sessions, compare them without redeploying the server:

```bash
python -m bench.compare_cache \
  --round-1-off results/cache-study/round-1-off \
  --round-1-on results/cache-study/round-1-on \
  --round-2-off results/cache-study/round-2-off \
  --round-2-on results/cache-study/round-2-on \
  --output-dir figures/cache-study \
  --require-cache-metrics
```

For published cache results, use `--require-cache-metrics` to require query, hit, and newly computed prefill counters for every window. Zero is a valid reading. Diagnostic runs can omit the flag when some telemetry is unavailable.

The comparison validates identical workloads within each pair, distinct seeds between rounds, matching client versions and declared server controls, four distinct server process identities, and the off→on/on→off execution order. It recomputes counter deltas from raw snapshots and rejects partial sessions, request mismatches, and inconsistent preparation or measurement phases. Dirty client worktrees are flagged because a shared Git revision cannot prove identical uncommitted code.

The output contains `comparison.json`, `comparison.csv`, and three figures exported as PNG and SVG: `01_cache_latency`, `02_cache_prefill`, and `03_server_timings`. JSON preserves per-round cache-on percentage changes; CSV contains each treatment's latency p50/p95, completed-work throughput, actual token totals, failures, finish reasons, and metric changes. Throughput uses the full measured elapsed time. Latency percentiles and token totals use successful requests; failures remain in the attempted-request count. Existing output directories are not overwritten. The JSON `kind` remains `cache_comparison`, which identifies the data format independently of its filename.

Each JSON/CSV row also includes `server_{phase}_mean_ms` and `server_{phase}_observations` for `queue`, `prefill`, `decode`, and `time_per_output_token`. Means use histogram sum/count deltas from the saved measurement window, weighted by observation counts across engines. TPOT is the mean of per-request TPOT observations. These are server means, not client percentiles or GPU kernel timings; the phases need not sum to client E2E latency. Missing timing telemetry is `null` in JSON and blank in CSV. An available histogram with no observations has count zero and an unavailable mean. Existing saved runs need no changes.

Keep the two rounds separate. They allow exploratory comparisons, but requests within one treatment are not independent replications, so there is no pooled speedup or confidence interval. Missing telemetry appears as `N/A` in diagnostic figures. Runs with fewer than 32 requests per scenario are pilots. Published results come from saved live measurements; offline figure tests use synthetic data.

### GPU Profiling Procedure (A10)

Follow the [profiling runbook](profiling.md) to deploy the A10 pair, verify readiness, capture and download traces, check GPU events, and shut down the app. Use its [offline analysis](profiling.md#offline-analysis) step to regenerate the summary.

For a separate diagnostic profiling deployment, set `INFERENCE_LAB_PROFILE_SESSION` to a unique session label such as `shared-c8-off-01`. Labels accept 1–64 ASCII letters, digits, underscores, or hyphens and must start with a letter or digit. An unset or blank value leaves profiling disabled.

This adds vLLM's `--profiler-config` for PyTorch Profiler and mounts the persistent Modal Volume `inference-lab-profiles` at `/profiles`. Traces target `/profiles/<session-label>/`; the startup log prints that directory. Stack, shape, memory, and FLOP recording are disabled, and trace compression is enabled. Capture still requires explicit `/start_profile` and `/stop_profile` calls; configuring the profiler does not start a capture. See the [vLLM 0.21 profiling documentation](https://docs.vllm.ai/en/v0.21.0/contributing/profiling/).

Each output contains `capture.json`, the original manifest as `workload.json`, `server.log`, and raw metric snapshots. `capture.json` records preparation and captured request results, timestamps, profiler start/stop outcomes, and the expected remote trace directory. Its `kind` is `profile_capture`, separate from benchmark results. A `completed` capture means requests and profiler shutdown validated; it does not verify that trace files persisted or contain GPU events. `trace_files_verified` remains false in the capture record; a separate trace receipt records the download and GPU-event checks. The driver neither deploys nor stops Modal apps nor downloads traces.

### Stop Any Live Deployment

Stop the application after a live procedure. The cache helper and profiling runbook include automatic shutdown; to stop it manually:

```bash
python -m modal app stop llm-inference-optimization-lab
```

Stopping the app ends active GPU containers but leaves persistent Modal Volumes intact.
