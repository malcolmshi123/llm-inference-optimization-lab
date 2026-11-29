# GPU profiling

The final two conditions in the [filing suite](filing-workload.md) are a separate
cache-off/on diagnostic. They use the same requests, rate, concurrency, and
token budget as the cache study, with PyTorch Profiler explicitly enabled.

`ServerConfig` mounts `/profiles/<session>/`, disables stack/shape/memory/FLOP
recording, and compresses traces. AIPerf starts and stops capture around the
requests. The runner attempts stop on exit, including failure paths. The
controller stops the final engine and commits the volume before download.
See [vLLM profiling](https://docs.vllm.ai/en/v0.21.0/contributing/profiling/)
and [Modal Volume persistence](https://modal.com/docs/guide/volumes).

## Recompute the diagnostic

```bash
python -m bench.filing_bench profiles \
  --run-dir inference-runs/filings/a10-study-01 \
  --output /path/to/new-profile-report.json
```

The validator uses raw client exports, metric snapshots, runtime GPU identity,
and the downloaded traces. Kernel events and execution annotations are read
again; a saved summary alone is insufficient. Missing kernels, changed fixed
controls, mismatched hardware, or disagreement with prefill counters fail.

For one trace's full kernel table and annotations:

```bash
python -m bench.filing_bench trace --input /path/to/worker-trace.json.gz \
  --output /path/to/new-trace-summary.json
```

Use `profile-off/trace-inventory.json` and `profile-on/trace-inventory.json` in
the saved study to identify GPU worker files. CPU-only frontend traces are
separate. Open worker traces in [Perfetto](https://ui.perfetto.dev/) to inspect
execution order and overlap.

## Interpretation

The A10 pair's summed kernel duration was 4371.7 ms off and 3276.6 ms on,
25.0% lower. Annotated context tokens were 24,154 and 8,186, agreeing with server
counters. Kernel calls increased from 38,466 to 60,396. Generated outputs matched.

Summed duration adds kernel durations; union duration merges overlaps; span
includes gaps. They describe different aspects of the capture. Execution
annotations are host scopes around model execution, so timestamp overlap alone
cannot attribute GPU time to prefill or decode. This single pair includes
profiler overhead and establishes no GPU-utilization or unprofiled-speedup claim.
