from abc import ABC, abstractmethod
from types import CodeType
from typing import Any

import playwright.sync_api

from . import get_global_demo_mode

# Prefix-indexed table of precompiled static action-set preludes registered by
# HighLevelActionSet.to_python_code(). Bounded to prevent unbounded growth when
# many ephemeral custom action sets are constructed.
_PRELUDE_KEY_LEN = 128
_MAX_REGISTERED_PRELUDES = 64
_COMPILED_PRELUDES: dict[str, list[tuple[str, CodeType]]] = {}
_REGISTERED_PRELUDE_COUNT = 0


def _register_compiled_prelude(prefix: str) -> None:
    """Register a precompiled static Python prelude for split execution."""
    global _REGISTERED_PRELUDE_COUNT
    if len(prefix) < _PRELUDE_KEY_LEN:
        return
    key = prefix[:_PRELUDE_KEY_LEN]
    bucket = _COMPILED_PRELUDES.get(key)
    if bucket is not None:
        for existing_prefix, _ in bucket:
            if existing_prefix == prefix:
                return
    if _REGISTERED_PRELUDE_COUNT >= _MAX_REGISTERED_PRELUDES:
        return
    compiled = compile(prefix, "<browsergym-action-includes>", "exec")
    if bucket is None:
        _COMPILED_PRELUDES[key] = [(prefix, compiled)]
    else:
        bucket.append((prefix, compiled))
    _REGISTERED_PRELUDE_COUNT += 1


class AbstractActionSet(ABC):
    def __init__(self, strict: bool = False):
        self.strict = strict

    @abstractmethod
    def describe(self, with_long_description: bool = True, with_examples: bool = True) -> str:
        """
        Returns a textual description of this action space.
        """

    @abstractmethod
    def example_action(self, abstract: bool) -> str:
        """
        Returns an example action as a string.
        """

    @abstractmethod
    def to_python_code(self, action) -> str:
        """
        Converts the given action to browsergym-compatible python code.

        Args:
            action: the action to convert.

        Returns:
            Executable python code that performs the action in a browsergym environment.
        """

    def to_tool_descriptor(self) -> list[Any]:
        """
        Converts the action set to a tool descriptor.

        Returns:
            A list of dictionaries describing the actions in the action set.
        """
        pass


def execute_python_code(
    code: str,
    page: playwright.sync_api.Page,
    send_message_to_user: callable,
    report_infeasible_instructions: callable,
):
    """
    Executes Python code in a new context, except for a playwright `page` object and a `send_message_to_user` function.

    WARNING: this is not safe!
    https://stackoverflow.com/questions/77655440/can-you-protect-a-python-variable-with-exec

    Args:
        code: the Python code to execute, as a string.
        page: the playwright page that will be made accessible to the code.
        send_message_to_user: utility function that will be made accessible to the code. It should take one text argument.
        report_infeasible_instructions: utility function that will be made accessible to the code. It should take one text argument.
    """

    globals_dict = {
        "page": page,
        "send_message_to_user": send_message_to_user,
        "report_infeasible_instructions": report_infeasible_instructions,
        "DEMO_MODE": get_global_demo_mode(),
    }

    if len(code) > _PRELUDE_KEY_LEN and code.startswith("import playwright.sync_api\n"):
        bucket = _COMPILED_PRELUDES.get(code[:_PRELUDE_KEY_LEN])
        if bucket is not None:
            for prefix, compiled_prefix in bucket:
                if code.startswith(prefix):
                    exec(compiled_prefix, globals_dict)
                    exec(code[len(prefix) :], globals_dict)
                    return

    exec(code, globals_dict)
