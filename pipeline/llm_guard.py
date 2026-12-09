"""Fail loud on a truncated LLM completion instead of saving a partial record.

core.py's llm()/llm_json() currently never look at finish_reason, so a
response cut off by max_tokens is returned and used as if it were complete.
This wraps any OpenAI-style chat completion response and raises instead.
"""
from __future__ import annotations


class TruncatedCompletionError(Exception):
    def __init__(self, finish_reason: str, context: str = ""):
        self.finish_reason = finish_reason
        self.context = context
        suffix = f" ({context})" if context else ""
        super().__init__(
            f"LLM completion did not finish cleanly (finish_reason={finish_reason!r}){suffix}. "
            "Refusing to use a partial response -- split the input and retry."
        )


def check_finish_reason(finish_reason: str, context: str = "") -> None:
    """Raise TruncatedCompletionError unless the completion finished normally.

    'stop' (model ended naturally) and 'tool_calls'/'function_call' (model
    chose to call a tool, relevant if/when tool use is added) are acceptable.
    'length' (hit max_tokens) and anything else is not.
    """
    if finish_reason in ("stop", "tool_calls", "function_call"):
        return
    raise TruncatedCompletionError(finish_reason, context)


def assert_response_complete(response, context: str = "") -> None:
    """Convenience wrapper for an OpenAI-SDK-shaped chat completion response."""
    finish_reason = response.choices[0].finish_reason
    check_finish_reason(finish_reason, context)
