"""Thin LLM call wrapper for the v2 pipeline.

Reuses core.py's already-configured OpenAI-compatible CLIENT (so API key
handling stays in one place) but, unlike core.llm()/llm_json(), always
checks finish_reason via pipeline.llm_guard and lets the caller choose the
model and max_tokens per call instead of using one hardcoded global --
needed so extraction can deliberately run on a cheap model during testing
without touching the legacy functions extract_generic.py still depends on.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

from openai import APIConnectionError, APIStatusError, APITimeoutError

import core
from pipeline import llm_guard

RETRY_ATTEMPTS = 4
RETRY_BASE_DELAY = 5

# A hung request used to block a worker for the SDK default of 10 minutes
# (the Orencia run sat for 6+ minutes with no output). Fail and retry sooner.
REQUEST_TIMEOUT = float(os.environ.get("LLM_TIMEOUT_SECONDS", "240"))

# gpt-5 / o-series are reasoning models: hidden "thinking" tokens count against
# max_completion_tokens. At the default effort this is slow and can eat the whole
# budget, ending in finish_reason="length" with empty output. Extraction is
# copy-and-structure work, not hard reasoning, so keep effort low.
REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "medium")
_REASONING_PREFIXES = ("gpt-5", "o3", "o4")


@dataclass
class LLMResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


def call(system: str, user: str, model: str, max_tokens: int = 4096, context: str = "",
         json_mode: bool = False) -> LLMResult:
    """One chat completion call. Raises llm_guard.TruncatedCompletionError if
    the completion was cut off -- never returns a partial response silently.

    json_mode=True sets response_format={"type": "json_object"}, which makes
    the API itself guarantee syntactically valid JSON (it does not guarantee
    our specific shape -- pydantic validation downstream still does that)."""
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    # Newer OpenAI models (gpt-5 family, o-series) reject max_tokens and
    # require max_completion_tokens instead; older ones (gpt-4o family) are
    # the reverse. Pick the parameter name by model family rather than
    # hardcoding one.
    token_param = "max_completion_tokens" if model.startswith(("gpt-5", "o1", "o3", "o4")) else "max_tokens"
    kwargs[token_param] = max_tokens
    if model.startswith(_REASONING_PREFIXES) and REASONING_EFFORT:
        kwargs["reasoning_effort"] = REASONING_EFFORT

    last_exc = None
    for attempt in range(RETRY_ATTEMPTS):
        try:
            response = core.CLIENT.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                timeout=REQUEST_TIMEOUT,
                **kwargs,
            )
            break
        except (APITimeoutError, APIConnectionError) as e:
            last_exc = e
            if attempt < RETRY_ATTEMPTS - 1:
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                print(f"        LLM request timed out / dropped ({type(e).__name__}), retrying in {delay}s...")
                time.sleep(delay)
                continue
            raise
        except APIStatusError as e:
            last_exc = e
            transient = e.status_code in (429, 503)
            if transient and attempt < RETRY_ATTEMPTS - 1:
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                print(f"        LLM backend busy (HTTP {e.status_code}), retrying in {delay}s...")
                time.sleep(delay)
                continue
            raise
    else:
        raise last_exc

    finish_reason = response.choices[0].finish_reason
    llm_guard.check_finish_reason(finish_reason, context=context)

    usage = response.usage
    return LLMResult(
        content=response.choices[0].message.content,
        model=model,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        finish_reason=finish_reason,
    )


def call_json(system: str, user: str, model: str, max_tokens: int = 4096,
              context: str = "", retries: int = 2) -> tuple[dict | list, LLMResult]:
    """call() plus JSON parsing with one retry-with-error-feedback on a parse failure.
    Always uses json_mode so the API itself guarantees syntactic validity."""
    result = None
    for attempt in range(retries + 1):
        result = call(system, user, model, max_tokens=max_tokens, context=context, json_mode=True)
        clean = re.sub(r"```(?:json)?|```", "", result.content).strip()
        match = re.search(r"(\{.*\}|\[.*\])", clean, re.DOTALL)
        if match:
            clean = match.group(1)
        try:
            return json.loads(clean), result
        except json.JSONDecodeError as e:
            if attempt < retries:
                print(f"        JSON parse failed (attempt {attempt+1}/{retries+1}): {e}")
                user = (
                    f"Your previous response was not valid JSON. Error: {e}\n\n"
                    f"Return ONLY valid JSON, nothing else:\n\n{result.content}"
                )
            else:
                raise
    raise RuntimeError("unreachable")  # pragma: no cover
