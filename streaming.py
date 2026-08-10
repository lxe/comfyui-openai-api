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
                ),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, stream: StreamPreviewPayload) -> io.NodeOutput:
        return io.NodeOutput(ui=ui.PreviewText(stream.text))
