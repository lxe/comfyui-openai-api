import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

import {
    PREVIEW_NODE_ATTRIBUTE,
    PREVIEW_ROOT_CLASS,
    PREVIEW_WIDGET_CLASS,
    findPreviewTextarea,
    isNearBottom,
    refreshPreviewPresentation,
} from "./preview_dom.mjs";

const EVENT_NAME = "oaiapi_stream_preview";
const PREVIEW_NODE = "OAIAPI_StreamingPreview";
const CHAT_NODE = "OAIAPI_ChatCompletion";
const STYLE_ID = "oaiapi-streaming-preview-style";

function textPreviewWidgets() {
    const helpers = window.comfyAPI?.textPreviewWidgets;
    if (!helpers) {
        throw new Error("ComfyUI text preview widgets are unavailable");
    }
    return helpers;
}

function installStyles() {
    if (document.getElementById(STYLE_ID)) return;

    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
        .${PREVIEW_ROOT_CLASS} .widget-text-preview textarea {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
                "Liberation Mono", "Courier New", monospace !important;
        }
        .${PREVIEW_WIDGET_CLASS} textarea {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
                "Liberation Mono", "Courier New", monospace !important;
        }
    `;
    document.head.appendChild(style);
}

function hidePlainTextModeWidget(node) {
    const mode = node.widgets?.find((widget) => widget.name === "preview_mode");
    if (!mode) return;

    mode.value = false;
    mode.options = { ...mode.options, hidden: true, serialize: false };
    mode.serialize = false;
}

function ensureTextPreviewWidget(node) {
    if (!node.widgets?.some((widget) => widget.name === "preview_text")) {
        textPreviewWidgets().addTextPreviewWidgets(node);
    }
    const preview = node.widgets?.find((widget) => widget.name === "preview_text");
    if (preview) {
        preview.props = {
            ...(preview.props ?? {}),
            class: PREVIEW_WIDGET_CLASS,
            [PREVIEW_NODE_ATTRIBUTE]: String(node.id),
        };
    }
    hidePlainTextModeWidget(node);
}

function updatePreview({ node: nodeId, text }) {
    if (nodeId === undefined || nodeId === null) return;

    const node = app.graph?.getNodeById?.(nodeId);
    if (!node || node.type !== PREVIEW_NODE) return;

    const textarea = findPreviewTextarea(nodeId);
    const follow = !textarea || isNearBottom(textarea);

    // These are the same helpers used by ComfyUI's built-in Save Text and
    // Preview Any nodes, so this is the stock read-only Textarea rather than a
    // custom approximation of one.
    ensureTextPreviewWidget(node);
    textPreviewWidgets().updateTextPreviewWidgets(node, {
        text: [String(text ?? "")],
    });
    node.setDirtyCanvas?.(true, true);

    // Vue flushes the widget value after this websocket event returns. One
    // frame applies the value and the next observes the final scrollHeight.
    requestAnimationFrame(() => {
        refreshPreviewPresentation(nodeId, follow);
        requestAnimationFrame(() => refreshPreviewPresentation(nodeId, follow));
    });
}

function removeUnlinkedLegacySockets(node) {
    if (node.type === PREVIEW_NODE) {
        for (let index = (node.outputs?.length ?? 0) - 1; index >= 0; index -= 1) {
            const output = node.outputs[index];
            const isLegacy =
                output?.name === "preview_target" ||
                output?.label === "Preview Destination";
            const isUnlinked = !Array.isArray(output?.links) || output.links.length === 0;
            if (isLegacy && isUnlinked) node.removeOutput(index);
        }
    }

    if (node.type === CHAT_NODE) {
        for (let index = (node.inputs?.length ?? 0) - 1; index >= 0; index -= 1) {
            const input = node.inputs[index];
            const isLegacy =
                input?.name === "stream_preview" ||
                input?.label === "Preview Destination";
            if (isLegacy && input?.link == null) node.removeInput(index);
        }
    }
}

app.registerExtension({
    name: "openai-api.streaming-preview",

    setup() {
        installStyles();
        api.addEventListener(EVENT_NAME, ({ detail }) => updatePreview(detail ?? {}));
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== PREVIEW_NODE && nodeData.name !== CHAT_NODE) return;
        const isPreviewType = nodeData.name === PREVIEW_NODE;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            if (isPreviewType) {
                ensureTextPreviewWidget(this);
                const onAdded = this.onAdded;
                this.onAdded = function () {
                    const addedResult = onAdded?.apply(this, arguments);
                    ensureTextPreviewWidget(this);
                    return addedResult;
                };
            }
            removeUnlinkedLegacySockets(this);
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = onExecuted?.apply(this, arguments);
            if (isPreviewType) {
                ensureTextPreviewWidget(this);
                textPreviewWidgets().updateTextPreviewWidgets(this, message ?? {});
            }
            return result;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            if (isPreviewType) ensureTextPreviewWidget(this);
            removeUnlinkedLegacySockets(this);
            return result;
        };
    },
});
