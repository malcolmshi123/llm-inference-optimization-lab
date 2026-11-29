# Reproduction

Run commands from the repository root in native Windows Git Bash. The current
filing workflow uses AIPerf as an HTTP client and Modal as the GPU host. WSL and
a local vLLM/PyTorch installation are unnecessary.

## Shared setup

Use Python 3.11–3.13. For a new Windows environment:

```bash
python -m venv .venv-benchmark
source .venv-benchmark/Scripts/activate
python -m pip install -r requirements-benchmark.txt
python -m aiperf --version
```

The requirements include `requirements.txt`, so export, deployment, collection,
and analysis share one environment. On Linux, activate `.venv-benchmark/bin/activate`.
For this checkout, the verified Windows environment already exists:

```bash
source .cache/aiperf-venv/Scripts/activate
```

Offline analysis needs only `requirements.txt`. The checked-in filing excerpts
are sufficient; PDFs and pypdf are optional extraction-verification inputs.

## Endpoint and authentication

Modal API credentials authorize deployment and private configuration calls.
Set up a Windows profile once with `python -m modal token new` if needed.
Existing Windows credentials can be reused in new terminals.

Modal proxy credentials authenticate HTTP requests. They are separate from
general API credentials. On this machine, load the existing private file:

```bash
source "$HOME/.config/inference-lab/modal.env"
```

It supplies `MODAL_PROXY_KEY`, `MODAL_PROXY_SECRET`, and the environment selection.
New login shells already load it. Keep the file outside the repository. The
retained-container controller discovers the HTTP endpoint automatically;
`VLLM_BASE_URL` is needed only for an individual direct-server run.

## Collect and stop

Follow the [filing runbook](filing-workload.md) to export two seeded passage
orders and collect all ten conditions. The deployment requests A10; whole-set
checks reject a change between A10 and A10G or any other hardware mismatch.
Profiler capture is limited to the two explicit diagnostic conditions.

Always stop a deployed app after collection:

```bash
python -m modal app stop llm-inference-optimization-lab --env main --yes
python -m modal app list --env main
```

Wait for the app state to become stopped. Deployment allocation, engine startup,
health probes, and trace download are outside the request timing window.

## Verify without a GPU

Use the [validation guide](validation.md) for cache and scheduling comparisons,
whole-set hardware checks, and raw profiling validation. The current evidence
uses Windows AIPerf on one A10. Archived vLLM-client/L4 and synthetic studies are
separate cohorts and support no cross-client or cross-GPU speedup claim.
