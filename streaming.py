from comfy_api.latest import io, ui

from .iotypes import ParamStreamPreview, StreamPreviewPayload


class StreamingPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OAIAPI_StreamingPreview",
            display_name="OpenAI API - Streaming Preview",
            category="OpenAI API",
            description="Displays live reasoning and response text from a connected OpenAI API chat completion.",
            inputs=[
                ParamStreamPreview.Input(
                    id="stream",
                    display_name="Stream",
                    tooltip="Connect the Stream output from a Chat Completion node.",
                    lazy=True,
                ),
                io.Boolean.Input(
                    id="enabled",
                    display_name="Enabled",
                    tooltip="Disable this preview without evaluating its connected chat completion.",
                    default=True,
                    advanced=True,
                ),
            ],
            is_output_node=True,
        )

    @classmethod
    def check_lazy_status(cls, stream: StreamPreviewPayload | None = None, enabled: bool = True) -> list[str]:
        return ["stream"] if enabled and stream is None else []

    @classmethod
    def execute(cls, stream: StreamPreviewPayload | None = None, enabled: bool = True) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(ui=ui.PreviewText(""))
        if stream is None:
            raise RuntimeError("OpenAI API Streaming Preview did not receive a stream")
        return io.NodeOutput(ui=ui.PreviewText(stream.text))
