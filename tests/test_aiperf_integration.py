import json
import os
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from bench.aiperf_client import AIPERF_VERSION, run_client
from bench.filing_bench import run_benchmark
from server_config import ServerConfig
from tests.test_cache_metrics import metric_text


@unittest.skipUnless(
    os.environ.get("INFERENCE_LAB_AIPERF_SMOKE_BUNDLE"),
    "Opt-in local AIPerf protocol smoke",
)
class AIPerfIntegrationTests(unittest.TestCase):
    def test_timeout_stops_child_services(self):
        import psutil

        command = [
            sys.executable,
            "-c",
            (
                "import subprocess,sys,time; "
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
                "print(child.pid,flush=True); time.sleep(30)"
            ),
        ]
        with self.assertRaises(subprocess.TimeoutExpired) as raised:
            run_client(command, timeout=1, text=True, encoding="utf-8")
        child_pid = int(raised.exception.stdout.strip())
        self.assertFalse(psutil.pid_exists(child_pid))

    def test_native_streaming_runner_and_profiler_without_gpu(self):
        bundle = Path(os.environ["INFERENCE_LAB_AIPERF_SMOKE_BUNDLE"]).resolve()
        workload = json.loads((bundle / "workload.json").read_text(encoding="utf-8"))
        expected = workload["requests"]
        for profile in (False, True):
            with self.subTest(profile=profile):
                self.check_profile(bundle, workload, expected, profile)

    def check_profile(self, bundle, workload, expected, profile):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            observed, controls = [], []

            class Handler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, *args):
                    pass

                def do_GET(self):
                    data = metric_text(finished={"stop": len(observed)}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def do_POST(self):
                    authenticated = (
                        self.headers.get("Modal-Key") == "fixture-key"
                        and self.headers.get("Modal-Secret") == "fixture-secret"
                    )
                    size = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(size)
                    if self.path != "/v1/completions":
                        controls.append((self.path, authenticated, len(observed)))
                        self.send_response(200)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    payload = json.loads(body)
                    observed.append((payload, authenticated))
                    request = next(
                        r for r in expected if r["prompt"] == payload["prompt"]
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for text, finish in (("fixture", None), ("", "stop")):
                        chunk = {
                            "object": "text_completion",
                            "id": "cmpl-fixture",
                            "created": 1,
                            "model": workload["model"],
                            "choices": [
                                {"index": 0, "text": text, "finish_reason": finish}
                            ],
                        }
                        if finish:
                            chunk["usage"] = {
                                "prompt_tokens": request["prompt_tokens"],
                                "completion_tokens": 1,
                                "total_tokens": request["prompt_tokens"] + 1,
                            }
                        time.sleep(0.02)
                        self.wfile.write(
                            ("data: " + json.dumps(chunk) + "\n\n").encode()
                        )
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True

            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            config = ServerConfig(profile_session="fixture" if profile else None)
            startup = root / "startup.txt"
            startup.write_text(
                "Starting vLLM server with command: "
                + " ".join(config.command())
                + '\nRuntime GPU identity: {"name":"NVIDIA A10","uuid":"GPU-local-fixture","memory_mib":23034,"driver_version":"fixture"}',
                encoding="utf-8",
            )
            try:
                with (
                    patch.dict(
                        os.environ,
                        MODAL_PROXY_KEY="fixture-key",
                        MODAL_PROXY_SECRET="fixture-secret",
                    ),
                    httpx.Client(
                        base_url=f"http://127.0.0.1:{server.server_port}",
                        headers={
                            "Modal-Key": "fixture-key",
                            "Modal-Secret": "fixture-secret",
                        },
                    ) as client,
                ):
                    run = run_benchmark(
                        bundle, root / "run", client, config, startup, 8, 8
                    )
            finally:
                server.shutdown()
            self.assertEqual(run["client_version"], AIPERF_VERSION)
            self.assertEqual(run["client_name"], "aiperf")
            self.assertEqual(run["verified_completions"], len(expected))
            self.assertEqual(
                [r["prompt"] for r, auth in observed],
                [r["prompt"] for r in expected],
            )
            self.assertTrue(all(auth for _, auth in observed))
            self.assertEqual(
                run["result"]["generated_texts"], ["fixture"] * len(expected)
            )
            self.assertGreater(
                run["result"]["median_e2el_ms"],
                run["result"]["median_ttft_ms"] + 10,
            )
            if profile:
                self.assertEqual(controls[0], ("/start_profile", True, 0))
                self.assertTrue(
                    all(
                        c == ("/stop_profile", True, len(expected))
                        for c in controls[1:]
                    )
                )
            else:
                self.assertEqual(controls, [])
            for artifact in (root / "run").rglob("*"):
                if artifact.is_file():
                    self.assertNotIn(
                        b"fixture-key", artifact.read_bytes(), str(artifact)
                    )
                    self.assertNotIn(
                        b"fixture-secret", artifact.read_bytes(), str(artifact)
                    )
