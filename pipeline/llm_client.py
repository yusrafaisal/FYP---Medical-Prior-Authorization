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
import threading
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

# Stages that only list or copy things get a lower default effort: listing a policy's headings does not need the
# same "thinking" as building a nested criteria tree. Override any stage with LLM_EFFORT_<STAGE>, for example
# LLM_EFFORT_AGENT_VERIFY=low, or set LLM_FAST=1 (scripts: --fast) to run every stage at low effort.
STAGE_EFFORT_DEFAULTS = {"discover_indications": "low"}


def effort_for(context: str) -> str:
    stage = (context or "").split("[")[0]
    specific = os.environ.get(f"LLM_EFFORT_{stage.upper()}")
    if specific:
        return specific
    if os.environ.get("LLM_FAST", "").strip().lower() in ("1", "true", "yes", "on"):
        return "low"
    if "LLM_REASONING_EFFORT" in os.environ:
        return REASONING_EFFORT
    return STAGE_EFFORT_DEFAULTS.get(stage, REASONING_EFFORT)


# At most this many requests are in flight at once across ALL threads (documents x indications), so raising the
# number of worker threads never turns into a burst of HTTP 429 "busy" errors.
_MAX_IN_FLIGHT = int(os.environ.get("LLM_MAX_IN_FLIGHT", "12"))
_IN_FLIGHT = threading.Semaphore(_MAX_IN_FLIGHT)

# Where the time goes: seconds and token counts per stage, summed over the run.
_STATS: dict[str, dict] = {}
_STATS_LOCK = threading.Lock()


def _record(stage: str, seconds: float, prompt_tokens: int, completion_tokens: int) -> None:
    with _STATS_LOCK:
        s = _STATS.setdefault(stage, {"calls": 0, "seconds": 0.0, "max_seconds": 0.0, "prompt": 0, "completion": 0})
        s["calls"] += 1
        s["seconds"] += seconds
        s["max_seconds"] = max(s["max_seconds"], seconds)
        s["prompt"] += prompt_tokens
        s["completion"] += completion_tokens


def stats_report() -> str:
    """One line per stage. 'total' adds up every call (it can exceed the wall-clock time, because calls overlap);
    'slowest' is the longest single call."""
    with _STATS_LOCK:
        rows = sorted(_STATS.items(), key=lambda kv: -kv[1]["seconds"])
        lines = ["LLM time by stage (calls overlap, so totals can exceed the wall-clock time):"]
        for stage, s in rows:
            lines.append(f"  {stage:<28} calls={s['calls']:<3} total={s['seconds']:7.1f}s  slowest={s['max_seconds']:6.1f}s  "
                         f"tokens in={s['prompt']} out={s['completion']}")
        return "\n".join(lines)


def reset_stats() -> None:
    with _STATS_LOCK:
        _STATS.clear()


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
    if model.startswith(_REASONING_PREFIXES):
        effort = effort_for(context)
        if effort:
            kwargs["reasoning_effort"] = effort

    last_exc = None
    started = time.monotonic()
    for attempt in range(RETRY_ATTEMPTS):
        try:
            with _IN_FLIGHT:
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
    _record((context or "call").split("[")[0], time.monotonic() - started,
            usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0)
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
