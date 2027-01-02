import hashlib

import pytest
from pyparsing.exceptions import ParseException

from browsergym.core.action import base as action_base
from browsergym.core.action.base import execute_python_code
from browsergym.core.action.highlevel import HighLevelActionSet
from browsergym.core.action.parsers import NamedArgument, highlevel_action_parser
from browsergym.core.action.python import PythonActionSet


class _DummyLocator:
    def __init__(self, log: list, bid: str):
        self._log = log
        self._bid = bid

    def click(self, **kwargs):
        self._log.append(("click", self._bid, kwargs))

    def fill(self, value, **kwargs):
        self._log.append(("fill", self._bid, value, kwargs))

    def scroll_into_view_if_needed(self, **kwargs):
        pass

    def count(self):
        return 1

    def frame_locator(self, selector):
        return self

    def get_by_test_id(self, bid):
        return _DummyLocator(self._log, bid)


class _DummyMouse:
    def __init__(self, log: list):
        self._log = log

    def wheel(self, dx, dy):
        self._log.append(("wheel", dx, dy))

    def move(self, x, y):
        self._log.append(("move", x, y))

    def click(self, x, y, button="left"):
        self._log.append(("mouse_click", x, y, button))


class _DummyKeyboard:
    def __init__(self, log: list):
        self._log = log

    def press(self, key):
        self._log.append(("press", key))

    def type(self, text, delay=None):
        self._log.append(("type", text, delay))


class _DummyPage:
    def __init__(self):
        self.log: list = []
        self.mouse = _DummyMouse(self.log)
        self.keyboard = _DummyKeyboard(self.log)
        self.timeouts: list = []

    def get_by_test_id(self, bid):
        return _DummyLocator(self.log, bid)

    def wait_for_timeout(self, ms):
        self.timeouts.append(ms)

    def goto(self, url):
        self.log.append(("goto", url))


@pytest.mark.parametrize(
    "action",
    [
        'click("a51")',
        "click('a51')",
        'fill("b534", "Hello \\"world\\"\\nline2 # not comment")',
        'fill("b534", """multi\nline "text" """)',
        "fill('b534', '''multi\nline 'text' ''')",
        'fill("b534", "cont\\\ninued")',
        'click("a51", button="right", modifiers=["Shift", "Control"])',
        'click("a51", button = "middle", modifiers = ("Shift", "Alt"), )',
        "scroll(0, -500)",
        "scroll(-50.2, -100.5)",
        "scroll(+50.2, .5)",
        "scroll(1e3, 2.5e-2)",
        'select_option("c48", ["red", "green", "blue"])',
        'select_option("c48", ())',
        'select_option("c48", (1,))',
        '# comment\nclick("a1") # inline\n  noop()  noop( )',
        'Here is code:\n```python\nclick("a1")\nfill("b2", "hi")\n```\nDone',
        'Let us do a noop(), then click("a1", ) # click("ignored")',
        "send_msg_to_user(\"call click('a1')\")",
        'foo("a1", click("a2"))',
        'click("a1" + "a2") click("a3")',
        'click("a1")\nnot_valid()',
        'click("a1") invalid trailing',
        "click(True, False, None)",
        'click("17" screen")',
        "click(a1)",
        "   # only comment\n",
        "",
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_to_python_code_matches_reference_parser(action: str, strict: bool):
    action_set = HighLevelActionSet(
        subsets=["chat", "infeas", "bid", "nav", "tab", "coord"], strict=strict
    )
    if strict:
        try:
            expected_calls = highlevel_action_parser.parse_string(action, parse_all=True).as_list()
        except ParseException:
            with pytest.raises(ParseException):
                action_set.to_python_code(action)
            return
        for name, _ in expected_calls:
            if name not in action_set.action_set:
                with pytest.raises(NameError):
                    action_set.to_python_code(action)
                return
        expected_tail = "".join(
            f"{name}({', '.join(repr(a) for a in args)})\n" for name, args in expected_calls
        )
        expected = action_set.python_includes + expected_tail
        actual = action_set.to_python_code(action)
        assert actual == expected
    else:
        try:
            raw_matches = highlevel_action_parser.search_string(action).as_list()
            expected_calls = sum(raw_matches, [])
            if not expected_calls:
                raise ValueError("Received an empty action.")
            for name, _ in expected_calls:
                if name not in action_set.action_set:
                    raise NameError(f"Invalid action type '{name}'.")
            expected_tail = "".join(
                f"{name}({', '.join(repr(a) for a in args)})\n" for name, args in expected_calls
            )
            expected = action_set.python_includes + expected_tail
        except Exception as exc:
            with pytest.raises(type(exc)):
                action_set.to_python_code(action)
            return

        actual = action_set.to_python_code(action)
        assert actual == expected


def test_to_python_code_strict_complex_nested_literals():
    action_set = HighLevelActionSet(subsets=["bid", "chat"], strict=True)
    action = (
        'click("a1", button="right", modifiers=["Shift", "Control"], ) '
        'fill("b2", "text", True)\n'
        "# comment\n"
        "noop()"
    )
    code = action_set.to_python_code(action)
    tail = code[len(action_set.python_includes) :]
    assert tail == (
        "click('a1', button='right', modifiers=['Shift', 'Control'])\n"
        "fill('b2', 'text', True)\n"
        "noop()\n"
    )
    assert (
        hashlib.sha256(code.encode()).hexdigest()
        == hashlib.sha256((action_set.python_includes + tail).encode()).hexdigest()
    )


@pytest.mark.parametrize(
    "invalid_action",
    [
        "a(x = 12, 12.2)",
        "a(12, 1 = 'text')",
        "a(True = 1)",
        "a(1-)",
        "a(1/2)",
        "a(1_000)",
        "a(0x10)",
        "a([1, 2",
        'a({"k": 1',
        "a((1, 2",
        'a("a" "b")',
        "import numpy as np",
        "",
    ],
)
def test_strict_parser_rejects_invalid_syntax(invalid_action: str):
    action_set = HighLevelActionSet(subsets=["bid"], strict=True)
    with pytest.raises(ParseException):
        action_set.to_python_code(invalid_action)


def test_execute_python_code_prelude_isolation_and_callbacks():
    action_set = HighLevelActionSet(
        subsets=["chat", "infeas", "bid", "nav", "tab", "coord"], retry_with_force=True
    )
    page = _DummyPage()
    sent: list[str] = []
    infeasible: list[str] = []

    # Execute multiple distinct actions sequentially and verify isolated globals
    code1 = action_set.to_python_code('click("a12", button="right")\nscroll(0, 250)')
    execute_python_code(code1, page, sent.append, infeasible.append)

    code2 = action_set.to_python_code('fill("bA4", "hello")\nsend_msg_to_user("done")')
    execute_python_code(code2, page, sent.append, infeasible.append)

    code3 = action_set.to_python_code('report_infeasible("missing data")\nnoop(25)')
    execute_python_code(code3, page, sent.append, infeasible.append)

    assert (
        "click",
        "a12",
        {"button": "right", "modifiers": [], "force": False, "timeout": 500},
    ) in page.log
    assert ("wheel", 0.0, 250.0) in page.log
    assert ("fill", "bA4", "hello", {"force": False, "timeout": 500}) in page.log
    assert sent == ["done"]
    assert infeasible == ["missing data"]
    assert page.timeouts == [25]


def test_execute_python_code_respects_global_demo_mode(monkeypatch):
    action_set = HighLevelActionSet(subsets=["coord"], demo_mode=None)
    page = _DummyPage()

    monkeypatch.setattr(action_base, "get_global_demo_mode", lambda: True)
    code = action_set.to_python_code('keyboard_type("ab")')
    execute_python_code(code, page, lambda x: None, lambda x: None)
    assert page.log == [("type", "ab", 1000.0)]

    page.log.clear()
    monkeypatch.setattr(action_base, "get_global_demo_mode", lambda: False)
    execute_python_code(code, page, lambda x: None, lambda x: None)
    assert page.log == [("type", "ab", None)]


def test_execute_python_code_fallback_on_mutated_includes_and_raw_code():
    action_set = HighLevelActionSet(subsets=["nav"])
    page = _DummyPage()

    # Mutating python_includes externally must still execute accurately via fallback
    action_set.python_includes = "def goto(url):\n    page.goto('mutated:' + url)\n"
    code = action_set.to_python_code('goto("https://example.com")')
    execute_python_code(code, page, lambda x: None, lambda x: None)
    assert page.log == [("goto", "mutated:https://example.com")]

    # Arbitrary non-prelude code also works identically
    page.log.clear()
    execute_python_code(
        "send_message_to_user('raw:' + page.url)",
        type("P", (), {"url": "https://test.local"})(),
        lambda x: page.log.append(("msg", x)),
        lambda x: None,
    )
    assert page.log == [("msg", "raw:https://test.local")]


def test_prelude_registry_is_bounded(monkeypatch):
    monkeypatch.setattr(action_base, "_COMPILED_PRELUDES", {})
    monkeypatch.setattr(action_base, "_REGISTERED_PRELUDE_COUNT", 0)
    monkeypatch.setattr(action_base, "_MAX_REGISTERED_PRELUDES", 4)

    for i in range(10):
        prefix = f"import playwright.sync_api\n# variant {i:02d}\n" + ("x = 1\n" * 25)
        action_base._register_compiled_prelude(prefix)

    assert action_base._REGISTERED_PRELUDE_COUNT == 4


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("page.click('a')", "page.click('a')"),
        ("text with ``` inline backticks", "text with ``` inline backticks"),
        ("```python\na = 1\n```\n```python\nb = 2\n```", "a = 1\n\nb = 2\n"),
        ("```python\r\na = 1\r\n```\r\n", "a = 1\r\n"),
    ],
)
def test_python_action_set_equivalence(raw: str, expected: str):
    assert PythonActionSet().to_python_code(raw) == expected


def test_named_argument_repr_and_nested_structures():
    action_set = HighLevelActionSet(subsets=["bid"], strict=True)
    code = action_set.to_python_code(
        'select_option("a1", ["x", 1, 2.5, (True, False, None), {"k": "v"}])'
    )
    assert code.endswith("select_option('a1', ['x', 1, 2.5, (True, False, None), {'k': 'v'}])\n")
    assert repr(NamedArgument("button", "left")) == "button='left'"
