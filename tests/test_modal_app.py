import json
import runpy
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from bench.cache_study import startup_command
from server_config import PROFILE_ROOT, PROFILE_SESSION_ENV, PROFILE_VOLUME_NAME


class ModalAppTests(unittest.TestCase):
    def test_wrong_gpu_stops_before_starting_vllm(self):
        modal, namespace = self.load_app({})
        self.assertEqual(modal.App.return_value.function.call_args.kwargs["gpu"], "A10")
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "subprocess.run",
                return_value=MagicMock(stdout="NVIDIA L4, GPU-test, 23028, 580\n"),
            ),
            patch("subprocess.Popen") as start,
            self.assertRaisesRegex(ValueError, "Expected actual GPU NVIDIA A10"),
        ):
            namespace["serve"]()
        start.assert_not_called()

    def load_app(self, environment):
        modal = MagicMock()
        modal.App.return_value.function.return_value = lambda function: function
        modal.concurrent.return_value = lambda function: function
        modal.web_server.return_value = lambda function: function
        image = modal.Image.from_registry.return_value

        for method in (
            "entrypoint",
            "uv_pip_install",
            "env",
            "add_local_python_source",
        ):
            getattr(image, method).return_value = image

        with (
            patch.dict(
                "sys.modules",
                {
                    "modal": modal,
                },
            ),
            patch.dict("os.environ", environment, clear=True),
        ):
            root = Path(__file__).resolve().parents[1]
            namespace = runpy.run_path(str(root / "modal_app.py"))

        return modal, namespace

    def test_default_deployment_keeps_only_the_existing_cache_mounts(self):
        modal, namespace = self.load_app({})
        self.assertEqual(
            modal.App.return_value.function.call_args.kwargs["scaledown_window"], 900
        )
        mounts = modal.App.return_value.function.call_args.kwargs["volumes"]
        self.assertEqual(set(mounts), {"/root/.cache/huggingface", "/root/.cache/vllm"})
        self.assertNotIn(
            PROFILE_VOLUME_NAME,
            [call.args[0] for call in modal.Volume.from_name.call_args_list],
        )
        self.assertNotIn(
            PROFILE_SESSION_ENV,
            modal.Image.from_registry.return_value.env.call_args.args[0],
        )

        with (
            patch.dict(
                "os.environ",
                {
                    "MODAL_CLOUD_PROVIDER": "CLOUD_PROVIDER_AWS",
                    "MODAL_REGION": "us-east",
                },
                clear=True,
            ),
            patch(
                "subprocess.run",
                return_value=MagicMock(stdout="NVIDIA A10, GPU-test, 22731, 580.0\n"),
            ) as probe,
            patch("subprocess.Popen") as start,
            patch("pathlib.Path.mkdir") as mkdir,
            patch("builtins.print") as output,
        ):
            namespace["serve"]()

        mkdir.assert_not_called()
        self.assertEqual(probe.call_args.args[0][0], "nvidia-smi")
        identity = output.call_args_list[0].args[0]
        self.assertTrue(identity.startswith("Runtime GPU identity: "))
        self.assertEqual(json.loads(identity.split(": ", 1)[1])["name"], "NVIDIA A10")
        self.assertEqual(
            json.loads(identity.split(": ", 1)[1])["cloud_provider"],
            "CLOUD_PROVIDER_AWS",
        )
        self.assertEqual(json.loads(identity.split(": ", 1)[1])["region"], "us-east")
        command = start.call_args.args[0]
        self.assertNotIn("--profiler-config", command)
        log = "Starting vLLM server with command: " + " ".join(command)
        self.assertEqual(startup_command(log, True), command)

    def test_profile_deployment_mounts_and_targets_persistent_storage(self):
        environment = {
            PROFILE_SESSION_ENV: "shared-c8-off-01",
        }
        modal, namespace = self.load_app(environment)
        mounts = modal.App.return_value.function.call_args.kwargs["volumes"]
        self.assertIn(PROFILE_ROOT, mounts)
        modal.Volume.from_name.assert_any_call(
            PROFILE_VOLUME_NAME, create_if_missing=True
        )
        image_environment = modal.Image.from_registry.return_value.env.call_args.args[0]
        self.assertEqual(image_environment[PROFILE_SESSION_ENV], "shared-c8-off-01")

        with (
            patch.dict("os.environ", environment, clear=True),
            patch(
                "subprocess.run",
                return_value=MagicMock(stdout="NVIDIA A10, GPU-test, 22731, 580.0\n"),
            ),
            patch("subprocess.Popen") as start,
            patch("pathlib.Path.mkdir") as mkdir,
            patch("builtins.print"),
        ):
            namespace["serve"]()

        mkdir.assert_called_once_with(parents=True, exist_ok=True)
        command = start.call_args.args[0]
        profiler = json.loads(command[command.index("--profiler-config") + 1])
        self.assertEqual(profiler["torch_profiler_dir"], "/profiles/shared-c8-off-01")

        with self.assertRaisesRegex(ValueError, "fixed cache-study controls"):
            startup_command(
                "Starting vLLM server with command: " + " ".join(command), True
            )


class ModalSessionTests(unittest.TestCase):
    def test_single_gpu_pool_and_private_http_endpoint(self):
        modal = MagicMock()
        modal.App.return_value.cls.return_value = lambda cls: cls
        modal.concurrent.return_value = lambda cls: cls
        for name in ("enter", "exit", "method", "asgi_app"):
            getattr(modal, name).return_value = lambda fn: fn
        image = MagicMock()
        profile_volume = MagicMock()
        image.add_local_python_source.return_value = image
        with (
            patch.dict("sys.modules", {"modal": modal}),
            patch(
                "server_config.build_modal_resources",
                return_value=(image, {PROFILE_ROOT: profile_volume}),
            ),
        ):
            namespace = runpy.run_path(
                str(Path(__file__).resolve().parents[1] / "modal_session_app.py")
            )
        options = modal.App.return_value.cls.call_args.kwargs
        image.add_local_python_source.assert_called_once_with("bench.server_session")
        self.assertEqual(options["gpu"], "A10")
        self.assertEqual(options["max_containers"], 1)
        self.assertTrue(modal.asgi_app.call_args.kwargs["requires_proxy_auth"])
        instance = namespace["ServingSession"]()
        instance.engine = MagicMock()
        instance.configure(False, 2048)
        config = instance.engine.restart.call_args.args[0]
        self.assertFalse(config.prefix_caching)
        self.assertEqual(config.max_num_batched_tokens, 2048)
        instance.configure(True, 2048, "study-on")
        self.assertEqual(
            instance.engine.restart.call_args.args[0].profile_session, "study-on"
        )
        instance.finish()
        instance.engine.stop.assert_called_once()
        profile_volume.commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
