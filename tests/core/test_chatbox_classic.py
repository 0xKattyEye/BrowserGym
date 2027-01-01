import json
import re
import shutil
import subprocess

import pytest

from browsergym.core.chat import CHATBOX_DIR, get_chatbox_classic


def _run_classic_chatbox_script(js_body: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable is not available")

    html = get_chatbox_classic(CHATBOX_DIR)
    match = re.search(r"<script>([\s\S]*?)</script>", html)
    assert match is not None, "chatbox.html must contain a <script> block"
    chatbox_script = match.group(1)

    harness = f"""
const elements = {{}};
function makeElement(tag) {{
    return {{
        tagName: tag.toUpperCase(),
        className: "",
        innerHTML: "",
        textContent: "",
        src: "",
        alt: "",
        value: "",
        style: {{}},
        children: [],
        appendChild(child) {{
            this.children.push(child);
            return child;
        }},
        scrollTop: 0,
        scrollHeight: 0,
    }};
}}
for (const id of ["chatBody", "chatDebug", "inputBox", "chatForm"]) {{
    elements[id] = makeElement("div");
}}
global.document = {{
    getElementById(id) {{
        return elements[id];
    }},
    createElement(tag) {{
        return makeElement(tag);
    }},
}};

{chatbox_script}
;
(async () => {{
const result = await (async () => {{
{js_body}
}})();
console.log(JSON.stringify(result));
}})().catch((err) => {{
    console.error(err && err.stack ? err.stack : String(err));
    process.exit(1);
}});
"""

    proc = subprocess.run(
        [node],
        input=harness,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node failed ({proc.returncode}): {proc.stderr}"
    return json.loads(proc.stdout)


def test_classic_chatbox_renders_message_from_three_argument_call():
    out = _run_classic_chatbox_script(
        """
        addChatMessage("assistant", "12:34:56", "Hello from assistant");
        addChatMessage("user", "12:34:57", "Click <submit>");
        addChatMessage("info", "12:34:58", "action: click('1')");
        const chatBody = document.getElementById("chatBody");
        const chatDebug = document.getElementById("chatDebug");
        return {
            body: chatBody.children.map(c => c.children.map(ch => ({tag: ch.tagName, cls: ch.className, html: ch.innerHTML}))),
            debug: chatDebug.children.map(c => c.children.map(ch => ({tag: ch.tagName, cls: ch.className, html: ch.innerHTML}))),
        };
        """
    )

    assistant_p = [c for c in out["body"][0] if c["tag"] == "P"][0]
    assert assistant_p["html"] == "Hello from assistant"
    assert assistant_p["html"] != "12:34:56"

    user_p = [c for c in out["body"][1] if c["tag"] == "P"][0]
    assert user_p["html"] == "Click &lt;submit&gt;"

    info_p = [c for c in out["debug"][0] if c["tag"] == "P"][0]
    assert info_p["html"] == "action: click('1')"


def test_classic_chatbox_supports_infeasible_role():
    out = _run_classic_chatbox_script(
        """
        addChatMessage("infeasible", "12:35:00", "No <form> found");
        const chatBody = document.getElementById("chatBody");
        return {
            count: chatBody.children.length,
            received: USER_MESSAGE_RECEIVED,
            body: chatBody.children[0].children.map(ch => ({tag: ch.tagName, cls: ch.className, html: ch.innerHTML})),
        };
        """
    )

    assert out["count"] == 1
    assert out["received"] is False
    p_nodes = [c for c in out["body"] if c["tag"] == "P"]
    assert len(p_nodes) == 1
    assert p_nodes[0]["html"] == "No &lt;form&gt; found"


def test_classic_chatbox_supports_user_image_role():
    out = _run_classic_chatbox_script(
        """
        addChatMessage("user_image", "12:35:01", "data:image/png;base64,AAAA");
        const chatBody = document.getElementById("chatBody");
        return {
            count: chatBody.children.length,
            received: USER_MESSAGE_RECEIVED,
            body: chatBody.children[0].children.map(ch => ({tag: ch.tagName, cls: ch.className, src: ch.src})),
        };
        """
    )

    assert out["count"] == 1
    assert out["received"] is False
    img_nodes = [c for c in out["body"] if c["tag"] == "IMG"]
    assert len(img_nodes) == 1
    assert img_nodes[0]["src"] == "data:image/png;base64,AAAA"


def test_classic_chatbox_send_msg_awaits_send_user_message_result():
    out = _run_classic_chatbox_script(
        """
        send_user_message = async (msg) => ["user", "09:15", msg];
        inputBox.value = "Hello interactive";
        await send_msg(inputBox.value);
        const chatBody = document.getElementById("chatBody");
        return {
            inputValue: inputBox.value,
            received: USER_MESSAGE_RECEIVED,
            body: chatBody.children[0].children.map(ch => ({tag: ch.tagName, html: ch.innerHTML})),
        };
        """
    )

    assert out["inputValue"] == ""
    assert out["received"] is True
    p_nodes = [c for c in out["body"] if c["tag"] == "P"]
    assert len(p_nodes) == 1
    assert p_nodes[0]["html"] == "Hello interactive"


def test_classic_chatbox_invalid_role_still_throws():
    out = _run_classic_chatbox_script(
        """
        try {
            addChatMessage("invalid_role", "12:00:00", "hello");
            return {threw: false};
        } catch (err) {
            return {threw: true, name: err.name, message: err.message};
        }
        """
    )

    assert out["threw"] is True
    assert out["name"] == "TypeError"
    assert "invalid_role" in out["message"]
