import copy
import unittest
from unittest.mock import MagicMock, patch

import httpx

from bench.hardware import require_same_container
from bench.server_session import EngineProxy, EngineSupervisor
from server_config import ServerConfig


class SessionIdentityTests(unittest.TestCase):
    def test_rejects_replacement_container_or_card(self):
        identity = {
            "name": "NVIDIA L4",
            "uuid": "GPU-one",
            "memory_mib": 23034,
            "driver_version": "620",
            "container_id": "ta-one",
            "cloud_provider": "CLOUD_PROVIDER_GCP",
            "region": "us-west",
        }
        require_same_container(identity, copy.deepcopy(identity))
        for key in ("uuid", "container_id", "region", "driver_version"):
            changed = {**identity, key: "different"}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "session"):
                require_same_container(identity, changed)
        with self.assertRaises(ValueError):
            require_same_container(identity, {**identity, "container_id": None})


class SupervisorTests(unittest.TestCase):
    def test_restart_stops_old_process_group_before_starting_new_engine(self):
        supervisor = EngineSupervisor()
        old = MagicMock(pid=111)
        supervisor.process = old
        events = []
        new = MagicMock(pid=222)
        new.poll.return_value = None
        with (
            patch("bench.server_session.signal.SIGKILL", 9, create=True),
            patch(
                "bench.server_session.os.killpg",
                side_effect=lambda *a: events.append("stop"),
                create=True,
            ),
            patch(
                "bench.server_session.subprocess.Popen",
                side_effect=lambda *a, **k: (events.append("start"), new)[1],
            ) as start,
            patch(
                "bench.server_session.gpu_identity", return_value={"name": "NVIDIA L4"}
            ),
            patch("bench.server_session.httpx.Client") as client,
            patch("builtins.print"),
        ):
            client.return_value.__enter__.return_value.get.return_value.status_code = (
                200
            )
            receipt = supervisor.restart(ServerConfig(prefix_caching=False))
        self.assertLess(events.index("stop"), events.index("start"))
        old.wait.assert_called()
        self.assertTrue(start.call_args.kwargs["start_new_session"])
        self.assertIn("--no-enable-prefix-caching", receipt["startup_command"])
        self.assertEqual(receipt["backend_pid"], 222)


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_preserves_chunks_and_strips_proxy_credentials(self):
        received = []

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: hello\n\n"
                yield b"data: [DONE]\n\n"

        def backend(request):
            received.append(request)
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=Stream()
            )

        proxy = EngineProxy(transport=httpx.MockTransport(backend))
        messages = []

        async def receive():
            return {
                "type": "http.request",
                "body": b'{"prompt":"filing"}',
                "more_body": False,
            }

        async def send(message):
            messages.append(message)

        await proxy(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/completions",
                "query_string": b"a=1&__modal_attempt_token=PRIVATE",
                "headers": [
                    (b"modal-key", b"PRIVATE"),
                    (b"content-type", b"application/json"),
                ],
            },
            receive,
            send,
        )
        self.assertEqual(received[0].url.path, "/v1/completions")
        self.assertEqual(received[0].url.query, b"a=1")
        self.assertNotIn("modal-key", received[0].headers)
        self.assertEqual(received[0].content, b'{"prompt":"filing"}')
        self.assertEqual(messages[0]["status"], 200)
        chunks = [m["body"] for m in messages if m["type"] == "http.response.body"]
        self.assertEqual(chunks, [b"data: hello\n\n", b"data: [DONE]\n\n", b""])

    async def test_absent_engine_returns_503(self):
        def unavailable(request):
            raise httpx.ConnectError("not running", request=request)

        app = EngineProxy(transport=httpx.MockTransport(unavailable))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/health")
        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
