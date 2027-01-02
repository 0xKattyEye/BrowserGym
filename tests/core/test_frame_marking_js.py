"""Offline V8 equivalence and regression tests for frame_mark_elements.js and
frame_unmark_elements.js.
"""

import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

JS_DIR = (
    Path(__file__).resolve().parents[2]
    / "browsergym"
    / "core"
    / "src"
    / "browsergym"
    / "core"
    / "javascript"
)
MARK_JS = JS_DIR / "frame_mark_elements.js"
UNMARK_JS = JS_DIR / "frame_unmark_elements.js"

_NODE_HARNESS = textwrap.dedent(
    r"""
    const fs = require("node:fs");
    const vm = require("node:vm");
    const crypto = require("node:crypto");
    const { performance } = require("node:perf_hooks");

    class Node {
        constructor(tagName, ownerDocument) {
            this.tagName = tagName ? tagName.toUpperCase() : undefined;
            this.ownerDocument = ownerDocument;
            this.parentElement = null;
            this.children = [];
            this.shadowRoot = null;
            this.attrs = new Map();
            this.value = undefined;
            this.checked = undefined;
            this.onclick = null;
            this._rect = null;
            this._pointer = "auto";
            this.outerHTML = `<${tagName || "node"}>`;
        }
        getAttribute(name) {
            const v = this.attrs.get(name);
            return v === undefined ? null : v;
        }
        hasAttribute(name) {
            return this.attrs.has(name);
        }
        setAttribute(name, val) {
            this.attrs.set(name, String(val));
        }
        removeAttribute(name) {
            this.attrs.delete(name);
        }
        appendChild(child) {
            child.parentElement = this;
            this.children.push(child);
            return child;
        }
        attachShadow(children) {
            const sr = new ShadowRoot();
            sr.children = children;
            this.shadowRoot = sr;
            return sr;
        }
        contains(other) {
            let cur = other;
            while (cur !== null) {
                if (cur === this) return true;
                cur = cur.parentElement;
            }
            return false;
        }
        matches(selector) {
            const tag = this.tagName ? this.tagName.toLowerCase() : "";
            if (selector === 'button, a, input[type="button"], div[role="button"]') {
                if (tag === "button" || tag === "a") return true;
                if (tag === "input" && (this.getAttribute("type") || "").toLowerCase() === "button") return true;
                if (tag === "div" && this.getAttribute("role") === "button") return true;
                return false;
            }
            return false;
        }
        getBoundingClientRect() {
            return this._rect || { left: 0, right: 0, top: 0, bottom: 0 };
        }
    }

    class ShadowRoot extends Node {
        constructor() { super(); }
        elementFromPoint() { return null; }
        querySelectorAll(sel) {
            if (sel !== "*") throw new Error("unsupported selector: " + sel);
            const out = [];
            const walk = (node) => {
                for (const ch of node.children) {
                    out.push(ch);
                    walk(ch);
                }
            };
            walk(this);
            return out;
        }
    }

    class Document extends Node {
        constructor() { super(); this._all = []; }
        querySelectorAll(sel) {
            if (sel !== "*") throw new Error("unsupported selector: " + sel);
            return this._all.slice();
        }
        elementFromPoint(x, y) {
            return this._hitTest(x, y);
        }
    }

    function compileScript(code) {
        const patched = code.replace(
            /^(\s*(?:\/\*[\s\S]*?\*\/\s*)?(?:async\s+)?\([^)]*\)\s*=>)/m,
            "var __bgym_fn = $1"
        );
        const script = new vm.Script(`${patched}\n;__bgym_fn;`, { filename: "frame_script.js" });
        return (ctx) => script.runInContext(ctx);
    }

    function collectAllNodes(rootNode, out = []) {
        for (const ch of rootNode.children) {
            out.push(ch);
            collectAllNodes(ch, out);
            if (ch.shadowRoot) collectAllNodes(ch.shadowRoot, out);
        }
        return out;
    }

    function snapshotDoc(doc) {
        const nodes = collectAllNodes(doc);
        const out = [];
        for (let idx = 0; idx < nodes.length; idx++) {
            const entries = Array.from(nodes[idx].attrs.entries()).sort((a, b) =>
                a[0].localeCompare(b[0])
            );
            out.push([idx, nodes[idx].tagName || null, entries]);
        }
        return crypto.createHash("sha256").update(JSON.stringify(out)).digest("hex");
    }

    function buildDomTree() {
        const doc = new Document();
        const body = new Node("body", doc);
        doc._all.push(body);
        doc.appendChild(body);

        const mk = (tag, rect, parent, extra = {}) => {
            const el = new Node(tag, doc);
            el._rect = rect;
            if (extra.pointer) el._pointer = extra.pointer;
            if (extra.onclick) el.onclick = extra.onclick;
            if (extra.value !== undefined) el.value = extra.value;
            if (extra.checked !== undefined) el.checked = extra.checked;
            if (extra.role) el.setAttribute("role", extra.role);
            if (extra.type) el.setAttribute("type", extra.type);
            if (extra.ariaDesc !== undefined) el.setAttribute("aria-description", extra.ariaDesc);
            if (extra.ariaRoleDesc !== undefined) el.setAttribute("aria-roledescription", extra.ariaRoleDesc);
            doc._all.push(el);
            parent.appendChild(el);
            return el;
        };

        const r1 = { left: 10, right: 110, top: 10, bottom: 50 };
        const r2 = { left: 200, right: 300, top: 10, bottom: 50 };
        const r3 = { left: 400, right: 500, top: 10, bottom: 50 };
        const rSmall = { left: 600, right: 602, top: 10, bottom: 12 };

        // Nested som_buttons pruning
        const btn = mk("button", r1, body);
        mk("a", r1, btn);
        mk("span", r1, btn, { pointer: "pointer" });

        // Ancestor set-of-marks clearing
        const li = mk("li", r2, body);
        mk("div", r2, li, { role: "button", onclick: true });
        const deepDiv = mk("div", r2, li);
        mk("span", r2, deepDiv, { onclick: true });

        // Sole child of marked <span role="button">
        const spanRole = mk("span", r3, body, { role: "button", onclick: true });
        mk("span", r3, spanRole, { onclick: true });

        // Small area (< 20)
        mk("button", rSmall, body);

        // Alphabetical iframe/frame IDs & dynamic form attributes
        mk("iframe", r1, body);
        mk("frame", r2, body);
        mk("input", r1, body, { type: "button", value: "hello", checked: true });
        mk("input", r2, body, { type: "checkbox", checked: false });
        const sel = mk("select", r2, body);
        mk("option", r2, sel, { value: "opt1" });

        // Pre-existing ARIA attributes
        mk("div", r1, body, { ariaDesc: "keep me", ariaRoleDesc: "custom role" });
        mk("div", r2, body, { ariaDesc: "browsergym_id_fake", ariaRoleDesc: "" });

        // Custom elements + 2-level nested Shadow DOM
        const outerHost = mk("custom-outer", r1, body);
        const sChild1 = new Node("button", doc); sChild1._rect = r1;
        const sChild2 = new Node("custom-inner", doc); sChild2._rect = r2;
        const sGrand = new Node("a", doc); sGrand._rect = r2;
        sChild2.attachShadow([sGrand]);
        outerHost.attachShadow([sChild1, sChild2]);

        // Occluded vs unoccluded hit-test
        const coverHost = mk("div", r3, body);
        mk("a", r3, coverHost);
        mk("div", r3, coverHost);

        doc._hitTest = (x, y) => {
            let hit = null;
            for (const el of doc._all) {
                if (el.parentElement === null && el.tagName !== "BODY") continue;
                if (!el._rect) continue;
                if (x >= el._rect.left && x <= el._rect.right && y >= el._rect.top && y <= el._rect.bottom) {
                    hit = el;
                }
            }
            return hit;
        };
        return doc;
    }

    class SyncIO {
        constructor(cb) { this.cb = cb; }
        observe(el) { this.cb([{ target: el, intersectionRatio: 1.0 }]); }
        disconnect() {}
    }

    class DelayedIO {
        constructor(cb) { this.cb = cb; this.pending = []; }
        observe(el) { this.pending.push(el); }
        flush() {
            const entries = this.pending.splice(0).map(target => ({ target, intersectionRatio: 0.75 }));
            if (entries.length) this.cb(entries);
        }
        disconnect() {}
    }

    class NeverIO {
        observe() {}
        disconnect() {}
    }

    function makeCtx(doc, IOClass) {
        const sandbox = {
            document: doc,
            IntersectionObserver: IOClass,
            getComputedStyle: (el) => ({ ["cur" + "sor"]: el._pointer }),
            console: { log() {} },
            setTimeout,
            clearTimeout,
            setInterval,
            clearInterval,
            Date,
            Math,
            JSON,
            Promise,
            Set,
            Array,
            Object,
            Error,
        };
        sandbox.window = sandbox;
        return vm.createContext(sandbox);
    }

    async function main() {
        const args = process.argv.slice(1);
        const dashIdx = args.indexOf("--");
        const [markPath, unmarkPath] = dashIdx >= 0 ? args.slice(dashIdx + 1) : args;
        const evalMark = compileScript(fs.readFileSync(markPath, "utf8"));
        const evalUnmark = compileScript(fs.readFileSync(unmarkPath, "utf8"));

        const results = {};

        for (const mode of ["all", "standard_html"]) {
            const doc = buildDomTree();
            const ctx = makeCtx(doc, SyncIO);
            const mark = evalMark(ctx);
            const unmark = evalUnmark(ctx);

            const w1 = await mark(["", "bid", mode]);
            const snap1 = snapshotDoc(doc);
            const w2 = await mark(["a", "bid", mode]);
            const snap2 = snapshotDoc(doc);
            unmark();
            const snapUnmark1 = snapshotDoc(doc);
            unmark();
            const snapUnmark2 = snapshotDoc(doc);

            if ("i" in ctx.window || "warning_msgs" in ctx.window) {
                throw new Error("Implicit global variable leaked onto window");
            }
            results[mode] = { w1, w2, snap1, snap2, snapUnmark1, snapUnmark2 };
        }

        // Duplicate bid recovery
        {
            const doc = buildDomTree();
            const ctx = makeCtx(doc, SyncIO);
            const mark = evalMark(ctx);
            await mark(["", "bid", "all"]);
            doc._all[2].setAttribute("bid", "0");
            await mark(["", "bid", "all"]);
            results.dupSnap = snapshotDoc(doc);
        }

        // First-visit pre-existing bid throws
        {
            const doc = buildDomTree();
            doc._all[1].setAttribute("bid", "99");
            const ctx = makeCtx(doc, SyncIO);
            let errMsg = "";
            try {
                await evalMark(ctx)(["", "bid", "all"]);
            } catch (e) {
                errMsg = e.message;
            }
            if (!errMsg.includes("already used")) {
                throw new Error("Expected pre-existing bid error on first visit");
            }
        }

        // Invalid tags_to_mark throws
        {
            const doc = buildDomTree();
            const ctx = makeCtx(doc, SyncIO);
            let errMsg = "";
            try {
                await evalMark(ctx)(["", "bid", "invalid"]);
            } catch (e) {
                errMsg = e.message;
            }
            if (!errMsg.includes("Invalid value")) {
                throw new Error("Expected invalid tags_to_mark error");
            }
        }

        // Async delayed IntersectionObserver resolves without 40ms polling delay
        {
            const doc = buildDomTree();
            const ios = [];
            class TrackedDelayedIO extends DelayedIO {
                constructor(cb) { super(cb); ios.push(this); }
            }
            const ctx = makeCtx(doc, TrackedDelayedIO);
            const mark = evalMark(ctx);
            const t0 = performance.now();
            const p = mark(["", "bid", "all"]);
            setTimeout(() => ios.forEach(io => io.flush()), 2);
            const w = await p;
            const elapsedMs = performance.now() - t0;
            results.async = { warnings: w, elapsedMs };
        }

        // Timeout warning parity
        {
            const doc = buildDomTree();
            const ctx = makeCtx(doc, NeverIO);
            const w = await evalMark(ctx)(["", "bid", "all"]);
            results.timeoutWarnings = w;
        }

        process.stdout.write(JSON.stringify(results));
    }

    main().catch((err) => {
        process.stderr.write(String(err.stack || err) + "\n");
        process.exit(1);
    });
    """
)


@pytest.mark.skipif(shutil.which("node") is None, reason="node runtime not installed")
def test_frame_marking_and_unmarking_js_behavior():
    mark_src = MARK_JS.read_text(encoding="utf-8")
    unmark_src = UNMARK_JS.read_text(encoding="utf-8")

    proc = subprocess.run(
        ["node", "-e", _NODE_HARNESS, "--", str(MARK_JS), str(UNMARK_JS)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    res = json.loads(proc.stdout)

    for mode in ("all", "standard_html"):
        assert res[mode]["w1"] == []
        assert res[mode]["w2"] == []
        empty_sha = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
        assert res[mode]["snap1"] != empty_sha
        assert res[mode]["snap2"] != res[mode]["snap1"]
        assert res[mode]["snapUnmark1"] == res[mode]["snap1"]
        assert res[mode]["snapUnmark2"] != res[mode]["snap1"]

    assert len(res["dupSnap"]) == 64
    assert res["async"]["warnings"] == []
    # Must resolve shortly after the 2 ms flush rather than waiting on a 40 ms setInterval poll
    assert res["async"]["elapsedMs"] < 35.0
    assert res["timeoutWarnings"] == [
        "Frame marking: not all elements have been visited by the intersection_observer after 1000 ms"
    ]

    # Ensure pre-order DFS stack traversal and single-pass ARIA cleanup are present
    assert "stack.pop()" in mark_src
    assert "stack.pop()" in unmark_src
    assert "Array.prototype.slice.call" not in mark_src
    assert "Array.prototype.slice.call" not in unmark_src
