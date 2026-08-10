from comfy_api.latest import io

from .iotypes import ParamStreamPreview, StreamPreviewPayload


class StreamingPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OAIAPI_StreamingPreview",
            display_name="OpenAI API - Streaming Preview",
            category="OpenAI API",
            description="Displays live reasoning and response text from a connected OpenAI API chat completion.",
            outputs=[
                ParamStreamPreview.Output(
                    id="preview_target",
                    display_name="Preview Destination",
                    tooltip="Connect this destination to a Chat Completion node to display its live stream here.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls) -> io.NodeOutput:
        node_id = getattr(getattr(cls, "hidden", None), "unique_id", None)
        if node_id is None:
            raise RuntimeError("OpenAI API Streaming Preview could not resolve its node ID")
        return io.NodeOutput(StreamPreviewPayload(str(node_id)))
