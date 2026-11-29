import modal

from bench.server_session import EngineProxy, EngineSupervisor
from server_config import (
    GPU_TYPE,
    PROFILE_ROOT,
    SERVER_SCALEDOWN_SECONDS,
    ServerConfig,
    build_modal_resources,
)

vllm_image, cache_mounts = build_modal_resources(enable_profiling=True)

app = modal.App("llm-inference-optimization-lab")


@app.cls(
    gpu=GPU_TYPE,
    image=vllm_image.add_local_python_source("bench.server_session"),
    volumes=cache_mounts,
    timeout=900,
    max_containers=1,
    scaledown_window=SERVER_SCALEDOWN_SECONDS,
)
@modal.concurrent(max_inputs=8)
class ServingSession:
    @modal.enter()
    def initialize(self):
        self.engine = EngineSupervisor()

    @modal.method()
    def configure(
        self,
        prefix_caching: bool,
        token_budget: int,
        profile_session: str | None = None,
    ):
        return self.engine.restart(
            ServerConfig(
                prefix_caching=prefix_caching,
                max_num_batched_tokens=token_budget,
                profile_session=profile_session,
            )
        )

    @modal.method()
    def finish(self):
        self.engine.stop()
        cache_mounts[PROFILE_ROOT].commit()

    @modal.asgi_app(requires_proxy_auth=True)
    def serve(self):
        return EngineProxy()

    @modal.exit()
    def shutdown(self):
        self.engine.stop()
