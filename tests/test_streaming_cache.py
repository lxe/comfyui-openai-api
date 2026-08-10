import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


COMFYUI_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(COMFYUI_ROOT))
completions = importlib.import_module(
    "custom_nodes.comfyui-openai-api.completions"
)
streaming = importlib.import_module(
    "custom_nodes.comfyui-openai-api.streaming"
)


class DynamicPromptStub:
    def __init__(self, nodes):
        self.nodes = nodes

    def all_node_ids(self):
        return self.nodes.keys()

    def get_node(self, node_id):
        return self.nodes[node_id]


class StreamingPreviewTests(unittest.TestCase):
    def test_completion_fingerprint_is_stable_without_force_regen(self):
        first = completions.ChatCompletion.fingerprint_inputs(
            model="local",
            prompt="hello",
            force_regen=False,
        )
        second = completions.ChatCompletion.fingerprint_inputs(
            model="local",
            prompt="hello",
            force_regen=False,
        )

        self.assertEqual(first, second)

    def test_force_regen_forces_execution(self):
        with patch.object(completions.time, "time_ns", side_effect=(101, 102)):
            first = completions.ChatCompletion.fingerprint_inputs(
                model="local",
                prompt="hello",
                force_regen=True,
            )
            second = completions.ChatCompletion.fingerprint_inputs(
                model="local",
                prompt="hello",
                force_regen=True,
            )

        self.assertNotEqual(first, second)

    def test_finds_connected_downstream_preview_nodes(self):
        nodes = {
            "chat": {"class_type": "OAIAPI_ChatCompletion", "inputs": {}},
            "preview": {
                "class_type": "OAIAPI_StreamingPreview",
                "inputs": {"stream": ["chat", 3]},
            },
            "other": {
                "class_type": "OAIAPI_StreamingPreview",
                "inputs": {"stream": ["another-chat", 3]},
            },
        }

        self.assertEqual(
            completions.find_stream_preview_node_ids(DynamicPromptStub(nodes), "chat"),
            ("preview",),
        )

    def test_stream_preview_uses_node_scoped_websocket_event(self):
        server = Mock(client_id="client")
        with patch.object(completions.PromptServer, "instance", server, create=True):
            completions.send_stream_preview("partial response", ("preview",))

        server.send_sync.assert_called_once_with(
            completions.STREAM_PREVIEW_EVENT,
            {"node": "preview", "text": "partial response"},
            "client",
        )

    def test_preview_is_a_downstream_output_node(self):
        chat_schema = completions.ChatCompletion.define_schema()
        preview_schema = streaming.StreamingPreview.define_schema()

        self.assertNotIn("stream_preview", [item.id for item in chat_schema.inputs])
        self.assertEqual(chat_schema.outputs[-1].id, "stream")
        self.assertEqual([item.id for item in preview_schema.inputs], ["stream", "enabled"])
        self.assertTrue(preview_schema.is_output_node)
        self.assertEqual(streaming.StreamingPreview.check_lazy_status(None, False), [])
        self.assertEqual(streaming.StreamingPreview.check_lazy_status(None, True), ["stream"])

        payload = completions.StreamPreviewPayload("Output\nhello")
        result = streaming.StreamingPreview.execute(payload)
        self.assertEqual(result.ui.as_dict(), {"text": ("Output\nhello",)})
        disabled = streaming.StreamingPreview.execute(enabled=False)
        self.assertEqual(disabled.ui.as_dict(), {"text": ("",)})

    def test_completion_streams_to_connected_sink_and_returns_final_payload(self):
        class Delta:
            content = "hello"
            refusal = None

            def model_dump(self):
                return {}

        chunk = SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(delta=Delta(), finish_reason="stop")],
        )

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def __iter__(self):
                return iter([chunk])

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=Mock(return_value=Stream()))
            )
        )
        dynprompt = DynamicPromptStub(
            {
                "chat": {"class_type": "OAIAPI_ChatCompletion", "inputs": {}},
                "preview": {
                    "class_type": "OAIAPI_StreamingPreview",
                    "inputs": {"stream": ["chat", 3]},
                },
            }
        )

        with (
            patch.object(
                completions.ChatCompletion,
                "hidden",
                SimpleNamespace(unique_id="chat", dynprompt=dynprompt),
            ),
            patch.object(completions, "send_stream_preview") as send_preview,
        ):
            result = completions.ChatCompletion.execute(
                client=client,
                model="local",
                prompt="hello",
            )

        self.assertEqual(result.args[0], "hello")
        self.assertEqual(result.args[3].text, "Output\nhello")
        self.assertEqual(send_preview.call_args_list[-1].args, ("Output\nhello", ("preview",)))


if __name__ == "__main__":
    unittest.main()
