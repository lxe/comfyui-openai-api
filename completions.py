import base64
from io import BytesIO
import json
import logging
import time
from typing import Any

import torch
import numpy as np
from PIL import Image
from openai import OpenAI
from openai.types.completion_usage import CompletionUsage
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam
from openai.types.chat.chat_completion_content_part_param import ChatCompletionContentPartParam

import comfy.model_management
from comfy_api.latest import io, ui
from comfy_execution.graph_utils import is_link
from server import PromptServer

from .iotypes import ParamClient, ParamHistory, ParamOptions, ParamStreamPreview, HistoryPayload, OptionsPayload, StreamPreviewPayload


logger = logging.getLogger(__name__)

STREAM_PREVIEW_EVENT = "oaiapi_stream_preview"


def comfy_image_to_base64_png_url(image: torch.Tensor) -> str:
    # Taken from the SaveImage ComfyUI node, convert the tensor into a regular image
    i = np.multiply(255., image.cpu().numpy())
    img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
    # Encode the image as PNG in base64 format
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    b64_png = base64.b64encode(buffer.getvalue())
    # Return the formated string URL
    return f"data:image/png;base64,{b64_png.decode('utf-8')}"


def format_usage(usage: CompletionUsage | None) -> str | None:
    if usage is None:
        return None

    text = f"Prompt tokens: {usage.prompt_tokens}"
    if usage.prompt_tokens_details is not None:
        details = []
        if usage.prompt_tokens_details.audio_tokens is not None and \
                usage.prompt_tokens_details.audio_tokens > 0:
            details.append(f"audio: {usage.prompt_tokens_details.audio_tokens}")
        if usage.prompt_tokens_details.cached_tokens is not None and \
                usage.prompt_tokens_details.cached_tokens > 0:
            details.append(f"cached: {usage.prompt_tokens_details.cached_tokens}")
        if details:
            text += f" ({', '.join(details)})"

    text += f"\nCompletion tokens: {usage.completion_tokens}"
    if usage.completion_tokens_details is not None:
        details = []
        if usage.completion_tokens_details.audio_tokens is not None and \
                usage.completion_tokens_details.audio_tokens > 0:
            details.append(f"audio: {usage.completion_tokens_details.audio_tokens}")
        if usage.completion_tokens_details.reasoning_tokens is not None and \
                usage.completion_tokens_details.reasoning_tokens > 0:
            details.append(f"reasoning: {usage.completion_tokens_details.reasoning_tokens}")
        if usage.completion_tokens_details.accepted_prediction_tokens is not None and \
                usage.completion_tokens_details.accepted_prediction_tokens > 0:
            details.append(f"prediction accepted: {usage.completion_tokens_details.accepted_prediction_tokens}")
        if usage.completion_tokens_details.rejected_prediction_tokens is not None and \
                usage.completion_tokens_details.rejected_prediction_tokens > 0:
            details.append(f"prediction rejected: {usage.completion_tokens_details.rejected_prediction_tokens}")
        if details:
            text += f" ({', '.join(details)})"

    return text


def extract_reasoning(delta: ChoiceDelta) -> str:
    data = delta.model_dump()
    fragments: list[str] = []
    seen: set[str] = set()
    for field in ("reasoning_content", "reasoning"):
        value = data.get(field)
        if isinstance(value, str) and value and value not in seen:
            fragments.append(value)
            seen.add(value)

    details = data.get("reasoning_details")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue
            for field in ("summary", "text"):
                value = detail.get(field)
                if isinstance(value, str) and value and value not in seen:
                    fragments.append(value)
                    seen.add(value)

    return "".join(fragments)


def format_stream_preview(reasoning: str, response: str) -> str:
    sections: list[str] = []
    if reasoning.strip():
        sections.append(f"Reasoning\n{reasoning.strip()}")
    if response.strip():
        sections.append(f"Output\n{response.strip()}")
    return "\n\n".join(sections) if sections else "Waiting for first token…"


def find_stream_preview_node_ids(dynprompt: Any, source_node_id: str) -> tuple[str, ...]:
    if dynprompt is None:
        return ()

    targets: list[str] = []
    for node_id in sorted(dynprompt.all_node_ids(), key=str):
        node = dynprompt.get_node(node_id)
        if node.get("class_type") != "OAIAPI_StreamingPreview":
            continue
        stream_input = node.get("inputs", {}).get("stream")
        if is_link(stream_input) and str(stream_input[0]) == source_node_id:
            targets.append(str(node_id))
    return tuple(targets)


def send_stream_preview(text: str, node_ids: tuple[str, ...]) -> None:
    server = PromptServer.instance
    if server.client_id is None:
        return
    for node_id in node_ids:
        server.send_sync(
            STREAM_PREVIEW_EVENT,
            {"node": node_id, "text": text},
            server.client_id,
        )


class ChatCompletion(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OAIAPI_ChatCompletion",
            display_name="OpenAI API - Chat Completion",
            category="OpenAI API",
            description="Generates text responses using OpenAI's chat completion API. Be sure to indicate a Vision Language Model if you are using an image input.",
            inputs=[
                ParamClient.Input(
                    id="client",
                    display_name="API Client",
                    tooltip="The OpenAI API client to use to perform the request"
                ),
                io.String.Input(
                    id="model",
                    display_name="Model",
                    tooltip="The model to use for generating text",
                    placeholder="Model name",
                ),
                io.Boolean.Input(
                    id="force_regen",
                    display_name="Force Regen",
                    tooltip="Set to true to always request a new text generation even if no widget input values have changed (no cache)",
                    default=False,
                ),
                io.String.Input(
                    id="prompt",
                    display_name="Prompt",
                    tooltip="The prompt to use for generating text",
                    multiline=True,
                    placeholder="user prompt is mandatory",
                ),
                io.String.Input(
                    id="system_prompt",
                    display_name="System Prompt",
                    optional=True,
                    tooltip="The system prompt to send along with the user prompt",
                    multiline=True,
                    placeholder="system/developer prompt is optional",
                ),
                ParamHistory.Input(
                    id="history",
                    display_name="History",
                    optional=True,
                    tooltip="Previous conversation history",
                ),
                ParamOptions.Input(
                    id="options",
                    display_name="Options",
                    optional=True,
                    tooltip="Additional options to pass with the request",
                ),
                io.Image.Input(
                    id="images",
                    display_name="image(s)",
                    optional=True,
                    tooltip="Image(s) to include in the request",
                ),
            ],
            outputs=[
                io.String.Output(
                    id="response",
                    display_name="Response",
                    tooltip="Generated text response",
                ),
                ParamHistory.Output(
                    id="complete_chatcompletion",
                    display_name="History",
                    tooltip="Conversation history",
                ),
                io.String.Output(
                    id="reasoning",
                    display_name="Reasoning",
                    tooltip="Reasoning content or summaries returned by the provider. Empty when unavailable.",
                ),
                ParamStreamPreview.Output(
                    id="stream",
                    display_name="Stream",
                    tooltip="Connect to an OpenAI API Streaming Preview node.",
                ),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
        )

    @classmethod
    def validate_inputs(cls, model: str, prompt: str) -> bool | str:
        if model == "":
            return "model must be specified"
        if prompt == "":
            return "prompt must be specified"
        return True

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        if kwargs.get("force_regen"):
            return str(time.time_ns())
        else:
            # Return a sorted key sorted JSON string of the inputs for fingerprinting
            # Remove force_regen as it will always be False in this path
            kwargs.pop("force_regen")
            return json.dumps(kwargs, sort_keys=True, separators=(',', ':'))

    @classmethod
    def execute(cls,
                client: OpenAI,
                model: str,
                prompt: str,
                system_prompt: str | None = None,
                history: HistoryPayload | None = None,
                options: OptionsPayload | None = None,
                images: torch.Tensor | None = None,
                force_regen: bool = False,
                ) -> io.NodeOutput:
        # Handle options
        seed: int | None = None
        temperature: float | None = None
        max_tokens: int | None = None
        top_p: float | None = None
        frequency_penalty: float | None = None
        presence_penalty: float | None = None
        use_developer_role: bool = False
        extra_body: dict[str, Any] = {}
        if options is not None:
            extra_body = options.get_options_copy()
            if "seed" in extra_body:
                seed = extra_body["seed"]
                del extra_body["seed"]
            if "temperature" in extra_body:
                temperature = extra_body["temperature"]
                del extra_body["temperature"]
            if "max_tokens" in extra_body:
                max_tokens = extra_body["max_tokens"]
                del extra_body["max_tokens"]
            if "top_p" in extra_body:
                top_p = extra_body["top_p"]
                del extra_body["top_p"]
            if "frequency_penalty" in extra_body:
                frequency_penalty = extra_body["frequency_penalty"]
                del extra_body["frequency_penalty"]
            if "presence_penalty" in extra_body:
                presence_penalty = extra_body["presence_penalty"]
                del extra_body["presence_penalty"]
            if "use_developer_role" in extra_body:
                use_developer_role = extra_body["use_developer_role"]
                del extra_body["use_developer_role"]
            # Streaming is owned by this node so progress and final outputs stay in sync.
            extra_body.pop("stream", None)
            extra_body.pop("stream_options", None)
        # Handle system prompt
        if history is not None:
            messages = history.get_msgs_copy()
            if system_prompt is not None and system_prompt != "":
                # Should we insert it at the beginning or replace the existing system message?
                first_msg_role = messages[0].get('role')
                if first_msg_role == "system" or first_msg_role == "developer":
                    # Replace the existing system message
                    if use_developer_role:
                        messages[0] = {
                            "role": "developer",  # need literal for type hint check
                            "content": system_prompt,
                        }
                    else:
                        messages[0] = {
                            "role": "system",  # need literal for type hint check
                            "content": system_prompt,
                        }
                else:
                    # insert a new system/dev message at the begining of the list
                    if use_developer_role:
                        messages.insert(0, {
                            "role": "developer",  # need literal for type hint check
                            "content": system_prompt,
                        })
                    else:
                        messages.insert(0, {
                            "role": "system",  # need literal for type hint check
                            "content": system_prompt,
                        })
        else:
            messages: list[ChatCompletionMessageParam] = []
            if system_prompt:
                if use_developer_role:
                    messages.append({
                        "role": "developer",  # need literal for type hint check
                        "content": system_prompt,
                    })
                else:
                    messages.append({
                        "role": "system",  # need literal for type hint check
                        "content": system_prompt,
                    })
        # Handle user message
        if images is not None:
            # ComfyUI IMAGE inputs are batched tensors. Preserve each batch item as
            # a separate multimodal content part, then send the user's prompt once.
            content: list[ChatCompletionContentPartParam] = []
            for image in images:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": comfy_image_to_base64_png_url(image)
                        }
                    }
                )
            content.append(
                {
                    "type": "text",
                    "text": prompt
                }
            )
            logger.info("[OpenAI API] Attaching %d image(s) to the user message", len(images))
            # Add the multi-modal content to the messages list
            messages.append(
                {
                    "role": "user",
                    "content": content,
                }
            )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": prompt
                }
            )
        token_budget = max_tokens if max_tokens is not None else "server default"
        logger.info("[OpenAI API] Chat completion started: model=%r, max_tokens=%s", model, token_budget)
        started_at = time.monotonic()
        own_node_id = getattr(getattr(cls, "hidden", None), "unique_id", None)
        preview_node_ids = find_stream_preview_node_ids(
            getattr(getattr(cls, "hidden", None), "dynprompt", None),
            str(own_node_id),
        ) if own_node_id is not None else ()
        if preview_node_ids:
            send_stream_preview(format_stream_preview("", ""), preview_node_ids)

        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            seed=seed,  # deprecated, should we remove it?
            temperature=temperature,
            # should be max_completion_tokens but only vLLM has implemented it so far, Ollama and TGI have not
            max_tokens=max_tokens,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            extra_body=extra_body,
            n=1,
            stream=True,
            stream_options={"include_usage": True},
        )
        response_parts: list[str] = []
        reasoning_parts: list[str] = []
        refusal_parts: list[str] = []
        finish_reason: str | None = None
        usage: CompletionUsage | None = None
        last_preview_at = 0.0
        with stream:
            for chunk in stream:
                comfy.model_management.throw_exception_if_processing_interrupted()
                if chunk.usage is not None:
                    usage = chunk.usage
                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                delta = choice.delta
                if delta.content:
                    response_parts.append(delta.content)
                reasoning_fragment = extract_reasoning(delta)
                if reasoning_fragment:
                    reasoning_parts.append(reasoning_fragment)
                if delta.refusal:
                    refusal_parts.append(delta.refusal)
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason

                now = time.monotonic()
                if preview_node_ids and now - last_preview_at >= 0.1:
                    send_stream_preview(
                        format_stream_preview("".join(reasoning_parts), "".join(response_parts)),
                        preview_node_ids,
                    )
                    last_preview_at = now

        response = "".join(response_parts)
        reasoning = "".join(reasoning_parts)
        refusal = "".join(refusal_parts)
        stream_preview = StreamPreviewPayload(format_stream_preview(reasoning, response))
        if preview_node_ids:
            send_stream_preview(stream_preview.text, preview_node_ids)

        elapsed = time.monotonic() - started_at
        logger.info(
            "[OpenAI API] Chat completion finished in %.1fs (finish_reason=%s)",
            elapsed,
            finish_reason,
        )

        stats = format_usage(usage)
        if stats:
            logger.info("[OpenAI API] Usage:\n%s", stats)

        if finish_reason == "length":
            result = "The truncated response was discarded." if response and response.strip() else "No final response was produced."
            raise RuntimeError(
                f"OpenAI API chat completion reached its token limit "
                f"(max_tokens={token_budget}). {result} Increase Max Tokens or reduce the requested reasoning."
            )

        if response is None or not response.strip():
            detail = " The server returned reasoning but no final answer." if reasoning else ""
            if refusal:
                detail += f" Refusal: {refusal}"
            raise RuntimeError(
                f"OpenAI API chat completion returned no text "
                f"(finish_reason={finish_reason}).{detail}"
            )

        messages.append(
            {
                "role": "assistant",
                "content": response
            }
        )
        return io.NodeOutput(
            response,
            HistoryPayload(messages),
            reasoning,
            stream_preview,
            ui=ui.PreviewText(stats) if stats else ui.PreviewText(""),
        )
