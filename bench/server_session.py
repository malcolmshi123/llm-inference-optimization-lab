import json
import os
import signal
import subprocess
import time
from pathlib import Path

import httpx

from bench.hardware import gpu_identity


class EngineSupervisor:
    def __init__(self):
        self.process = None

    def stop(self):
        if self.process is None:
            return
        process = self.process
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
        self.process = None

    def restart(self, config):
        self.stop()
        identity = {**gpu_identity(), "container_id": os.environ.get("MODAL_TASK_ID")}
        command = config.command()
        if config.profile_directory:
            Path(config.profile_directory).mkdir(parents=True, exist_ok=True)
        print("Runtime GPU identity: " + json.dumps(identity), flush=True)
        print("Starting vLLM server with command: " + " ".join(command), flush=True)
        self.process = subprocess.Popen(command, start_new_session=True)
        deadline = time.monotonic() + 600
        with httpx.Client(timeout=5) as client:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError("vLLM exited during startup; see container logs")
                try:
                    if client.get("http://127.0.0.1:8000/health").status_code == 200:
                        return {
                            "runtime_gpu": identity,
                            "startup_command": command,
                            "backend_pid": self.process.pid,
                        }
                except httpx.HTTPError:
                    pass
                time.sleep(1)
        self.stop()
        raise TimeoutError("vLLM did not become ready within 600 seconds")


class EngineProxy:
    def __init__(self, transport=None):
        self.transport = transport

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                if event["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif event["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            raise ValueError("Only HTTP inference requests are supported")
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        excluded = {
            b"host",
            b"connection",
            b"content-length",
            b"transfer-encoding",
            b"keep-alive",
            b"upgrade",
            b"te",
            b"trailer",
            b"proxy-authorization",
            b"proxy-authenticate",
            b"modal-key",
            b"modal-secret",
        }
        headers = [
            (key, value)
            for key, value in scope.get("headers", [])
            if key.lower() not in excluded
        ]
        path = scope.get("raw_path", scope["path"].encode()).decode("ascii")
        query = b"&".join(
            part
            for part in scope.get("query_string", b"").split(b"&")
            if part and part.partition(b"=")[0] != b"__modal_attempt_token"
        )
        if query:
            path += "?" + query.decode("ascii")
        started = False
        try:
            async with (
                httpx.AsyncClient(
                    base_url="http://127.0.0.1:8000",
                    timeout=None,
                    transport=self.transport,
                ) as client,
                client.stream(
                    scope["method"], path, headers=headers, content=bytes(body)
                ) as response,
            ):
                response_headers = [
                    (k, v) for k, v in response.headers.raw if k.lower() not in excluded
                ]
                await send(
                    {
                        "type": "http.response.start",
                        "status": response.status_code,
                        "headers": response_headers,
                    }
                )
                started = True
                async for chunk in response.aiter_raw():
                    await send(
                        {
                            "type": "http.response.body",
                            "body": chunk,
                            "more_body": True,
                        }
                    )
                await send(
                    {"type": "http.response.body", "body": b"", "more_body": False}
                )
        except httpx.HTTPError:
            if started:
                raise
            await send({"type": "http.response.start", "status": 503, "headers": []})
            await send(
                {
                    "type": "http.response.body",
                    "body": b"Inference engine unavailable",
                    "more_body": False,
                }
            )
