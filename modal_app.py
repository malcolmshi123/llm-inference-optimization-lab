import modal

from server_config import (
    GPU_TYPE,
    SERVER_SCALEDOWN_SECONDS,
    VLLM_PORT,
    ServerConfig,
    build_modal_resources,
)

vllm_image, cache_mounts = build_modal_resources()

app = modal.App("llm-inference-optimization-lab")


@app.function(
    gpu=GPU_TYPE,
    image=vllm_image,
    volumes=cache_mounts,
    timeout=900,
    max_containers=1,
    scaledown_window=SERVER_SCALEDOWN_SECONDS,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=VLLM_PORT, startup_timeout=600, requires_proxy_auth=True)
def serve():
    import json
    import subprocess
    from pathlib import Path

    config = ServerConfig.from_env()
    command = config.command()
    from bench.hardware import gpu_identity

    print("Runtime GPU identity: " + json.dumps(gpu_identity()), flush=True)

    if config.profile_directory is not None:
        Path(config.profile_directory).mkdir(parents=True, exist_ok=True)
        print("Profiler traces directory:", config.profile_directory, flush=True)

    print("Starting vLLM server with command:", " ".join(command), flush=True)
    subprocess.Popen(command)
