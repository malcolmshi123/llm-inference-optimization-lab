# Validate the tooling and evidence

The commands below use no GPU, deployment, API credentials, or model weights.
Install `requirements.txt` and run from the repository root. Use fresh output
paths: report commands refuse to overwrite existing files.

## Cache report

```bash
python -m bench.filing_bench summarize \
  --run-dir inference-runs/filings/a10-study-01 \
  --output /path/to/new-cache-report.json
```

This rechecks workload digests, raw AIPerf payloads/metrics, saved results,
completion counters, idle snapshots, process identities, folder treatments,
execution order, and one GPU/container. Percentage changes should match the
[saved cache report](../inference-runs/filings/a10-study-01/summary.json).

## Scheduling and the complete hardware set

```bash
python -m bench.filing_bench compare \
  --left inference-runs/filings/a10-study-01/r1-budget2048-long/run.json \
  --right inference-runs/filings/a10-study-01/r1-budget4096-long/run.json \
  --treatment scheduling
python -m bench.filing_bench compare \
  --left inference-runs/filings/a10-study-01/r2-budget2048-long/run.json \
  --right inference-runs/filings/a10-study-01/r2-budget4096-long/run.json \
  --treatment scheduling
python -m bench.filing_bench validate-set --expected-gpu 'NVIDIA A10' \
  --runs inference-runs/filings/a10-study-01/*/run.json
```

Both comparisons express 4096 relative to 2048, even though collection order
reversed. Profiled runs are excluded from timing comparisons. The hardware
command must include all ten runs, not just one pair; it requires matching
observed model, memory, and driver. Collection also enforces the same physical
GPU, container, cloud/region, and ten distinct engine processes.

## Profiling report

```bash
python -m bench.filing_bench profiles \
  --run-dir inference-runs/filings/a10-study-01 \
  --output /path/to/new-profile-report.json
```

The command rereads compressed worker traces, validates raw requests and
counter windows, checks fixed controls and fresh processes, matches trace GPU
names to runtime identity, and reconciles annotated context tokens with newly
computed prefill tokens. It requires one annotated GPU worker per treatment.
Results should match the [saved diagnostic](../inference-runs/filings/a10-study-01/profiling-summary.json).

## README figures

```bash
python -m bench.filing_figures
```

This revalidates all ten conditions against raw AIPerf exports, server counters,
and profiling traces before writing four PNG/SVG pairs under `figures/`.
It checks the shared hardware and client controls, keeps both rounds separate,
and leaves measured evidence unchanged. Each image embeds source record hashes
and measurement values. Running it again replaces the generated figures.
Use `--output-dir /path/to/new-figures` to write elsewhere.

The charts share a blue/orange palette in `bench/plot_style.py`. The
[architecture HTML](../figures/system-architecture.html) is the editable source
for its README SVG.

## Regression checks

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg \
  python -m unittest tests.test_filing_analysis tests.test_filing_bench \
  tests.test_filing_session tests.test_aiperf_client tests.test_filing_figures -v
```

An optional full CPU suite is `python -m unittest discover -s tests -v`.
The opt-in local streaming integration smoke additionally requires the
benchmark environment and an exported short workload:

```bash
INFERENCE_LAB_AIPERF_SMOKE_BUNDLE=.cache/filings-short \
  python -m unittest tests.test_aiperf_integration -v
```

That smoke uses fixed responses from a local test server. It verifies the real
client subprocess, exact prompts, auth, streaming, profiler control calls,
redaction, and timeout cleanup; it does not measure inference performance.
