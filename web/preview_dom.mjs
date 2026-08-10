export const PREVIEW_ROOT_CLASS = "oaiapi-streaming-preview-node";
export const PREVIEW_WIDGET_CLASS = "oaiapi-streaming-preview-widget";
export const PREVIEW_NODE_ATTRIBUTE = "data-oaiapi-preview-node-id";

const PREVIEW_TEXTAREA_SELECTOR =
    '.widget-text-preview textarea[aria-label="preview_text"]';

export function isNearBottom(element, tolerance = 12) {
    return element.scrollHeight - element.scrollTop - element.clientHeight <= tolerance;
}

export function findNodeRoot(nodeId, root = document) {
    const wanted = String(nodeId);
    for (const element of root.querySelectorAll("[data-node-id]")) {
        if (element.getAttribute("data-node-id") === wanted) return element;
    }
    return null;
}

export function findPreviewTextarea(nodeId, root = document) {
    const nodeTextarea = findNodeRoot(nodeId, root)?.querySelector(PREVIEW_TEXTAREA_SELECTOR);
    if (nodeTextarea) return nodeTextarea;

    const wanted = String(nodeId);
    for (const element of root.querySelectorAll(`[${PREVIEW_NODE_ATTRIBUTE}]`)) {
        if (element.getAttribute(PREVIEW_NODE_ATTRIBUTE) !== wanted) continue;
        const textarea = element.querySelector("textarea");
        if (textarea) return textarea;
    }
    return null;
}

export function refreshPreviewPresentation(nodeId, follow, root = document) {
    const nodeRoot = findNodeRoot(nodeId, root);
    nodeRoot?.classList.add(PREVIEW_ROOT_CLASS);
    const textarea = findPreviewTextarea(nodeId, root);
    if (!textarea) return false;

    if (follow) textarea.scrollTop = textarea.scrollHeight;
    return true;
}
