"""Fast single-pass parser for BrowserGym high-level action calls.

Matches the grammar of ``browsergym.core.action.parsers.highlevel_action_parser``
(Python-like function calls with string, number, list, tuple, dict, boolean,
None, and keyword arguments, plus ``#`` line comments) without pyparsing
combinator backtracking overhead.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from pyparsing.exceptions import ParseException

from .parsers import NamedArgument

# Exact Latin-1 identifier class matching pyparsing_common.identifier()
_IDENT_CHAR = r"[A-Z_a-z\u00aa\u00b5\u00ba\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]"
_IDENT_CONT = r"[0-9A-Z_a-z\u00aa\u00b5\u00b7\u00ba\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]"

_WS_COMMENT_RE = re.compile(r"(?:\s+|#[^\n]*)+")

# In non-strict mode, skip top-level `#` comments and jump straight to
# candidate function call heads in C.
_CALL_HEAD_RE = re.compile(rf"#[^\n]*|({_IDENT_CHAR}{_IDENT_CONT}*)\s*\(")

# Single master tokenizer regex: skips leading whitespace/comments and matches
# the next token in one C-level regex call.
_TOKEN_RE = re.compile(
    rf"(?:(?:\s+|#[^\n]*)*)"
    rf"(?:"
    rf'"(?!"")([^"\\\n\r]*)"'
    rf"|'(?!'')([^'\\\n\r]*)'"
    rf'|("""(?:\\[\s\S]|(?!""")[^\\])*"""|\'\'\'(?:\\[\s\S]|(?!\'\'\')[^\\])*\'\'\''
    rf'|"(?:\\[\s\S]|[^"\\\n\r])*"|\'(?:\\[\s\S]|[^\'\\\n\r])*\')'
    rf"|([+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+)"
    rf"|([+-]?\d+)"
    rf"|({_IDENT_CHAR}{_IDENT_CONT}*)"
    rf"|([()\[\]{{}}:,=])"
    rf")"
)

# Group index constants matching _TOKEN_RE
_G_SIMPLE_DQ = 1
_G_SIMPLE_SQ = 2
_G_COMPLEX_STR = 3
_G_FLOAT = 4
_G_INT = 5
_G_IDENT = 6
_G_PUNCT = 7


def _parse_error(text: str, pos: int, msg: str) -> ParseException:
    return ParseException(text, loc=pos, msg=msg)


def _skip_ws(text: str, pos: int, n: int) -> int:
    if pos >= n:
        return pos
    ch = text[pos]
    if ch == " ":
        nxt = pos + 1
        if nxt >= n:
            return nxt
        c2 = text[nxt]
        if c2 != " " and c2 != "#" and c2 not in "\t\n\r\f\v":
            return nxt
    elif ch == "\n":
        nxt = pos + 1
        if nxt >= n:
            return nxt
        c2 = text[nxt]
        if c2 != " " and c2 != "#" and c2 not in "\t\n\r\f\v":
            return nxt
    m = _WS_COMMENT_RE.match(text, pos)
    return m.end() if m is not None else pos


def _parse_container(text: str, pos: int, n: int, pch: str, end_pos: int) -> tuple[Any, int]:
    if pch == "[":
        items: list[Any] = []
        pos = _skip_ws(text, end_pos, n)
        if pos < n and text[pos] == "]":
            return items, pos + 1
        while True:
            val, pos = _parse_element(text, pos, n)
            items.append(val)
            if pos < n and text[pos] == "]":
                return items, pos + 1
            if pos < n and text[pos] == ",":
                pos += 1
                if pos < n and text[pos] == "]":
                    return items, pos + 1
                if pos < n and text[pos] in " \t\n\r\f\v#":
                    pos = _skip_ws(text, pos, n)
                    if pos < n and text[pos] == "]":
                        return items, pos + 1
                continue
            pos = _skip_ws(text, pos, n)
            if pos >= n:
                raise _parse_error(text, pos, "Expected ']'")
            c = text[pos]
            if c == "]":
                return items, pos + 1
            if c == ",":
                pos = _skip_ws(text, pos + 1, n)
                if pos < n and text[pos] == "]":
                    return items, pos + 1
                continue
            raise _parse_error(text, pos, f"Expected ',' or ']', found {c!r}")

    if pch == "(":
        items = []
        pos = _skip_ws(text, end_pos, n)
        if pos < n and text[pos] == ")":
            return (), pos + 1
        while True:
            val, pos = _parse_element(text, pos, n)
            items.append(val)
            if pos < n and text[pos] == ")":
                return tuple(items), pos + 1
            if pos < n and text[pos] == ",":
                pos += 1
                if pos < n and text[pos] == ")":
                    return tuple(items), pos + 1
                if pos < n and text[pos] in " \t\n\r\f\v#":
                    pos = _skip_ws(text, pos, n)
                    if pos < n and text[pos] == ")":
                        return tuple(items), pos + 1
                continue
            pos = _skip_ws(text, pos, n)
            if pos >= n:
                raise _parse_error(text, pos, "Expected ')'")
            c = text[pos]
            if c == ")":
                return tuple(items), pos + 1
            if c == ",":
                pos = _skip_ws(text, pos + 1, n)
                if pos < n and text[pos] == ")":
                    return tuple(items), pos + 1
                continue
            raise _parse_error(text, pos, f"Expected ',' or ')', found {c!r}")

    result: dict[str, Any] = {}
    pos = _skip_ws(text, end_pos, n)
    if pos < n and text[pos] == "}":
        return result, pos + 1
    while True:
        if pos >= n or (text[pos] != '"' and text[pos] != "'"):
            pos = _skip_ws(text, pos, n)
        if pos >= n or (text[pos] != '"' and text[pos] != "'"):
            raise _parse_error(text, pos, "Expected string key in dict")
        if text[pos] == '"':
            ms = _TOKEN_RE.match(text, pos)
            if ms is None or (ms.lastindex != _G_SIMPLE_DQ and ms.lastindex != _G_COMPLEX_STR):
                raise _parse_error(text, pos, "Invalid string key in dict")
            key = (
                ms.group(_G_SIMPLE_DQ)
                if ms.lastindex == _G_SIMPLE_DQ
                else ast.literal_eval(ms.group(_G_COMPLEX_STR))
            )
        else:
            ms = _TOKEN_RE.match(text, pos)
            if ms is None or (ms.lastindex != _G_SIMPLE_SQ and ms.lastindex != _G_COMPLEX_STR):
                raise _parse_error(text, pos, "Invalid string key in dict")
            key = (
                ms.group(_G_SIMPLE_SQ)
                if ms.lastindex == _G_SIMPLE_SQ
                else ast.literal_eval(ms.group(_G_COMPLEX_STR))
            )
        pos = ms.end()
        if pos < n and text[pos] == ":":
            pos += 1
        else:
            pos = _skip_ws(text, pos, n)
            if pos >= n or text[pos] != ":":
                raise _parse_error(text, pos, "Expected ':' in dict")
            pos += 1
        val, pos = _parse_element(text, pos, n)
        result[key] = val
        if pos < n and text[pos] == "}":
            return result, pos + 1
        if pos < n and text[pos] == ",":
            pos += 1
            if pos < n and text[pos] == "}":
                return result, pos + 1
            if pos < n and text[pos] in " \t\n\r\f\v#":
                pos = _skip_ws(text, pos, n)
                if pos < n and text[pos] == "}":
                    return result, pos + 1
            continue
        pos = _skip_ws(text, pos, n)
        if pos >= n:
            raise _parse_error(text, pos, "Expected '}'")
        c = text[pos]
        if c == "}":
            return result, pos + 1
        if c == ",":
            pos = _skip_ws(text, pos + 1, n)
            if pos < n and text[pos] == "}":
                return result, pos + 1
            continue
        raise _parse_error(text, pos, f"Expected ',' or '}}', found {c!r}")


def _parse_element(text: str, pos: int, n: int) -> tuple[Any, int]:
    m = _TOKEN_RE.match(text, pos)
    if m is None:
        pos = _skip_ws(text, pos, n)
        raise _parse_error(text, pos, "Unexpected token or end of text")

    g = m.lastindex
    if g == _G_SIMPLE_DQ or g == _G_SIMPLE_SQ:
        return m.group(g), m.end()

    if g == _G_IDENT:
        ident = m.group(_G_IDENT)
        if ident == "True":
            return True, m.end()
        if ident == "False":
            return False, m.end()
        if ident == "None":
            return None, m.end()
        raise _parse_error(text, m.start(_G_IDENT), f"Unexpected identifier {ident!r}")

    if g == _G_FLOAT:
        return float(m.group(_G_FLOAT)), m.end()

    if g == _G_INT:
        return int(m.group(_G_INT)), m.end()

    if g == _G_COMPLEX_STR:
        raw = m.group(_G_COMPLEX_STR)
        try:
            return ast.literal_eval(raw), m.end()
        except (SyntaxError, ValueError) as exc:
            raise _parse_error(text, m.start(_G_COMPLEX_STR), f"Invalid string: {exc}") from exc

    pch = m.group(_G_PUNCT)
    if pch in ("[", "(", "{"):
        return _parse_container(text, pos, n, pch, m.end())

    raise _parse_error(text, m.start(_G_PUNCT), f"Unexpected token {pch!r}")


def _parse_named_args_tail(
    text: str, pos: int, n: int, args: list[Any], first_name: str
) -> tuple[list[Any], int]:
    val, pos = _parse_element(text, pos, n)
    args.append(NamedArgument(name=first_name, value=val))
    while True:
        if pos < n and text[pos] == ")":
            return args, pos + 1
        pos = _skip_ws(text, pos, n)
        if pos >= n:
            raise _parse_error(text, pos, "Expected ')'")
        c = text[pos]
        if c == ")":
            return args, pos + 1
        if c != ",":
            raise _parse_error(text, pos, f"Expected ',' or ')', found {c!r}")
        pos = _skip_ws(text, pos + 1, n)
        if pos < n and text[pos] == ")":
            return args, pos + 1
        m = _TOKEN_RE.match(text, pos)
        if m is None or m.lastindex != _G_IDENT:
            raise _parse_error(text, pos, "Expected named argument")
        name = m.group(_G_IDENT)
        if name in ("True", "False", "None"):
            raise _parse_error(text, pos, "Keyword cannot be a keyword literal")
        pos = m.end()
        if pos < n and text[pos] == "=":
            pos += 1
        else:
            pos = _skip_ws(text, pos, n)
            if pos >= n or text[pos] != "=":
                raise _parse_error(text, pos, "Expected '=' in named argument")
            pos += 1
        val, pos = _parse_element(text, pos, n)
        args.append(NamedArgument(name=name, value=val))


def _parse_call_args(text: str, pos: int, n: int) -> tuple[list[Any], int]:
    """Parse ``( [pos_args] [named_args] )`` starting right after ``(``."""
    if pos < n and text[pos] == ")":
        return [], pos + 1

    pos = _skip_ws(text, pos, n)
    args: list[Any] = []
    if pos < n and text[pos] == ")":
        return args, pos + 1

    while True:
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            raise _parse_error(text, _skip_ws(text, pos, n), "Expected argument")
        g = m.lastindex
        if g == _G_IDENT:
            name = m.group(_G_IDENT)
            if name == "True":
                args.append(True)
                pos = m.end()
            elif name == "False":
                args.append(False)
                pos = m.end()
            elif name == "None":
                args.append(None)
                pos = m.end()
            else:
                after = m.end()
                if after < n and text[after] == "=":
                    args, end_pos = _parse_named_args_tail(text, after + 1, n, args, name)
                    return args, end_pos
                p2 = _skip_ws(text, after, n)
                if p2 < n and text[p2] == "=":
                    args, end_pos = _parse_named_args_tail(text, p2 + 1, n, args, name)
                    return args, end_pos
                raise _parse_error(text, m.start(_G_IDENT), f"Unexpected identifier {name!r}")
        elif g == _G_SIMPLE_DQ or g == _G_SIMPLE_SQ:
            args.append(m.group(g))
            pos = m.end()
        elif g == _G_FLOAT:
            args.append(float(m.group(_G_FLOAT)))
            pos = m.end()
        elif g == _G_INT:
            args.append(int(m.group(_G_INT)))
            pos = m.end()
        elif g == _G_COMPLEX_STR:
            raw = m.group(_G_COMPLEX_STR)
            try:
                args.append(ast.literal_eval(raw))
            except (SyntaxError, ValueError) as exc:
                raise _parse_error(text, m.start(_G_COMPLEX_STR), f"Invalid string: {exc}") from exc
            pos = m.end()
        elif g == _G_PUNCT and m.group(_G_PUNCT) in ("[", "(", "{"):
            val, pos = _parse_container(text, pos, n, m.group(_G_PUNCT), m.end())
            args.append(val)
        else:
            raise _parse_error(text, pos, "Unexpected token")
        if pos < n and text[pos] == ")":
            return args, pos + 1
        if pos < n and text[pos] == ",":
            pos += 1
            if pos < n and text[pos] == ")":
                return args, pos + 1
            if pos < n and text[pos] in " \t\n\r\f\v#":
                pos = _skip_ws(text, pos, n)
                if pos < n and text[pos] == ")":
                    return args, pos + 1
            continue
        pos = _skip_ws(text, pos, n)
        if pos >= n:
            raise _parse_error(text, pos, "Expected ')'")
        c = text[pos]
        if c == ")":
            return args, pos + 1
        if c == ",":
            pos = _skip_ws(text, pos + 1, n)
            if pos < n and text[pos] == ")":
                return args, pos + 1
            continue
        raise _parse_error(text, pos, f"Expected ',' or ')', found {c!r}")


def parse_highlevel_actions(action: str, strict: bool = False) -> list[tuple[str, list[Any]]]:
    """Parse one or more high-level action calls from ``action``.

    Args:
        action: High-level action string (possibly containing comments, whitespace,
            or surrounding prose/markdown when ``strict=False``).
        strict: When ``True``, requires the entire input to match valid action calls
            and raises ``pyparsing.exceptions.ParseException`` otherwise.
            When ``False``, scans the text and returns all valid calls found.

    Returns:
        List of ``(function_name, function_args)`` tuples.
    """
    if "\t" in action:
        action = action.expandtabs()

    n = len(action)
    calls: list[tuple[str, list[Any]]] = []

    if strict:
        pos = _skip_ws(action, 0, n)
        if pos >= n:
            raise _parse_error(action, pos, "Expected identifier, found end of text")
        while True:
            m = _TOKEN_RE.match(action, pos)
            if m is None or m.lastindex != _G_IDENT:
                raise _parse_error(action, pos, "Expected identifier")
            func_name = m.group(_G_IDENT)
            p = m.end()
            if p < n and action[p] == "(":
                p += 1
            else:
                p = _skip_ws(action, p, n)
                if p >= n or action[p] != "(":
                    raise _parse_error(action, p, "Expected '('")
                p += 1
            args, pos = _parse_call_args(action, p, n)
            calls.append((func_name, args))
            if pos < n:
                pos = _skip_ws(action, pos, n)
            if pos >= n:
                break
        return calls

    # Non-strict scan mode: skip `#` comments and jump to `ident(` heads in C
    pos = 0
    search = _CALL_HEAD_RE.search
    while pos < n:
        m = search(action, pos)
        if m is None:
            break
        func_name = m.group(1)
        if func_name is None:
            pos = m.end()
            continue
        try:
            args, call_end = _parse_call_args(action, m.end(), n)
        except ParseException:
            pos = m.end()
            continue
        calls.append((func_name, args))
        pos = call_end

    return calls
