import assert from "node:assert/strict";
import test from "node:test";

import {
    PREVIEW_NODE_ATTRIBUTE,
    PREVIEW_ROOT_CLASS,
    findNodeRoot,
    isNearBottom,
    refreshPreviewPresentation,
} from "../web/preview_dom.mjs";

function fakeNodeRoot(id, textarea = null) {
    const classes = new Set();
    return {
        classes,
        classList: { add: (name) => classes.add(name) },
        getAttribute: (name) => (name === "data-node-id" ? String(id) : null),
        querySelector: () => textarea,
    };
}

function fakeClassicWidget(id, textarea) {
    return {
        getAttribute: (name) => (name === PREVIEW_NODE_ATTRIBUTE ? String(id) : null),
        querySelector: () => textarea,
    };
}

test("near-bottom detection leaves room for rounding", () => {
    assert.equal(isNearBottom({ scrollHeight: 300, scrollTop: 188, clientHeight: 100 }), true);
    assert.equal(isNearBottom({ scrollHeight: 300, scrollTop: 150, clientHeight: 100 }), false);
});

test("findNodeRoot uses an exact node id", () => {
    const first = fakeNodeRoot(12);
    const second = fakeNodeRoot(123);
    const root = { querySelectorAll: () => [first, second] };

    assert.equal(findNodeRoot(12, root), first);
    assert.equal(findNodeRoot("123", root), second);
});

test("presentation is scoped and only scrolls when following", () => {
    const textarea = { scrollHeight: 480, scrollTop: 90 };
    const node = fakeNodeRoot(7, textarea);
    const root = { querySelectorAll: () => [node] };

    assert.equal(refreshPreviewPresentation(7, false, root), true);
    assert.equal(textarea.scrollTop, 90);
    assert.equal(node.classes.has(PREVIEW_ROOT_CLASS), true);

    refreshPreviewPresentation(7, true, root);
    assert.equal(textarea.scrollTop, 480);
});

test("classic canvas widgets are found by their custom-node marker", () => {
    const textarea = { scrollHeight: 250, scrollTop: 0 };
    const widget = fakeClassicWidget(44, textarea);
    const root = {
        querySelectorAll: (selector) =>
            selector === "[data-node-id]" ? [] : [widget],
    };

    assert.equal(refreshPreviewPresentation(44, true, root), true);
    assert.equal(textarea.scrollTop, 250);
});
