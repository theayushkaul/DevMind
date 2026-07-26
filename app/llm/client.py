"""
app/llm/client.py
──────────────────
A shared LLM wrapper with Groq as the primary provider and Gemini as fallback.

Why this exists (see also: conversation with Ayush on LangChain vs direct SDK):
SecurityCheckerNode, LogicBugDetectorNode, and StyleCheckerNode all do the
exact same low-level dance:
    1. Send a system prompt + user content to Groq
    2. Get back a chat completion
    3. Parse the response text as JSON
    4. Handle every way that can go wrong (timeouts, rate limits, malformed
       JSON, empty responses, wrong schema)

Rather than re-implement that four times with four slightly different bugs,
every checker node calls `call_llm_json()` from this module. The node only
owns its system prompt and its domain-specific parsing of the "findings" key.

When Groq's daily token cap is exhausted, calls automatically fall back to
Gemini. Per-minute Groq limits still use the normal backoff/retry policy.

Design decisions:
- We use the raw `groq` SDK, not LangChain's ChatGroq wrapper. This gives us
  direct access to `response.usage` for token tracking (your `reviews` table
  needs `tokens_used`), and keeps the JSON-repair logic fully visible rather
  than buried inside an abstraction layer.
- Retries are handled explicitly here (not just relying on the SDK's built-in
  `max_retries`) because we want different behaviour for different failure
  classes: a rate limit (429) should back off and retry; a malformed JSON
  response should NOT retry the network call, just fail fast and let the
  calling node fall back to empty findings.
- `call_llm_json()` returns a `LLMCallResult` dataclass rather than raising
  on parse failure. Nodes check `result.success` and act accordingly. This
  mirrors the same philosophy as DiffParserNode: errors are data, not control
  flow, so one failed node doesn't crash the LangGraph pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from groq import APIError, APIStatusError, APITimeoutError, Groq, RateLimitError

logger = logging.getLogger(__name__)
from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "qwen/qwen3.6-27b"
GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"

# Conservative defaults. Code review prompts are long (diff + RAG context),
# completions are short (structured JSON), so we bias the token budget
# toward input.
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.1  # low temperature: we want consistent, deterministic
                           # findings, not creative variation between runs

# Retry policy for transient failures (rate limits, timeouts, 5xx).
# We do NOT retry on malformed JSON — that's a model output problem, not a
# transient network problem, and retrying won't fix it.
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 1.0
BACKOFF_MULTIPLIER = 2.0

# Daily limits cannot be resolved by waiting a few seconds, unlike TPM limits.
_DAILY_CAP_MARKERS = ("tokens per day", " tpd", "tpd")

# Reasoning-capable models (e.g. Qwen3) spend completion tokens on a hidden
# chain-of-thought before emitting the final answer. Groq counts that thinking
# against max_tokens, so a verbose reasoning pass can exhaust the whole budget
# and leave zero tokens for the actual JSON output (response comes back
# truncated with empty content). Our checker prompts need a deterministic,
# structured JSON answer, not chain-of-thought, so we disable reasoning for
# these models via `reasoning_effort="none"`. Non-reasoning models reject this
# parameter outright (400 "reasoning_effort is not supported with this
# model"), so it must only be sent when the model actually supports it.
_REASONING_MODEL_MARKERS = ("qwen3",)


def _is_reasoning_model(model: str) -> bool:
    normalized = model.lower()
    return any(marker in normalized for marker in _REASONING_MODEL_MARKERS)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class LLMCallResult:
    """
    The outcome of a single call_llm_json() invocation.

    Exactly one of (data, error) is meaningful depending on `success`:
        success=True  → `data` holds the parsed JSON dict, `error` is None
        success=False → `data` is None, `error` describes what went wrong

    `raw_response` is kept even on failure — it's invaluable for debugging
    a checker node that keeps producing empty findings: was the LLM call
    itself broken, or did the model just return malformed JSON?
    """

    success: bool
    data: Optional[Dict[str, Any]]
    error: Optional[str]
    raw_response: Optional[str]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    provider: str = "groq"

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# ---------------------------------------------------------------------------
# Client singleton
# ---------------------------------------------------------------------------

_client: Optional[Groq] = None
_gemini_client: Any = None


def get_client() -> Groq:
    """
    Lazily construct a singleton Groq client.

    Lazy construction matters in the Lambda context: the API key is read
    from the environment at call time, not at import time, which avoids
    import-time crashes in test environments where GROQ_API_KEY isn't set
    and lets us monkeypatch `get_client` cleanly in tests.
    """
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY environment variable is not set. "
                "Set it in .env (local dev) or Lambda environment config (prod)."
            )
        _client = Groq(api_key=api_key)
    return _client


def reset_client() -> None:
    """Reset the singleton. Used by tests to inject a mock client cleanly."""
    global _client, _gemini_client
    _client = None
    _gemini_client = None


def _get_gemini_client() -> Any | None:
    """Return a lazily-created Gemini client, or None when it is not configured."""
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None

    try:
        from google import genai
    except ImportError:
        logger.warning("Gemini fallback unavailable: google-genai is not installed")
        return None

    _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def call_llm_json(
    system_prompt: str,
    user_content: str,
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> LLMCallResult:
    """
    Call Groq with a system + user prompt, expecting a JSON object back.

    This is the ONLY function checker nodes should call to talk to the LLM.
    It handles:
        - Network-level retries with exponential backoff (rate limits, timeouts)
        - Stripping markdown code fences models sometimes wrap JSON in
          (e.g. "```json\\n{...}\\n```") even when told not to
        - JSON parse failures (returned as a failed LLMCallResult, not raised)
        - Token usage extraction for cost tracking

    Args:
        system_prompt: The role + task description (e.g. SecurityCheckerNode's
                        system prompt from the project plan).
        user_content:  The diff chunk + RAG context to review.
        model:         Groq model ID. Defaults to Qwen/Qwen3.6-27B.
        max_tokens:    Response token budget.
        temperature:   Sampling temperature. Low by default for consistency.

    Returns:
        LLMCallResult — always returned, never raises for LLM-level failures.
        May raise RuntimeError if GROQ_API_KEY is missing (a config error,
        not a runtime error, so it's appropriate to fail loudly).
    """
    try:
        client = get_client()
    except RuntimeError as exc:
        logger.warning("Groq is unavailable; attempting Gemini fallback: %s", exc)
        return _call_gemini(system_prompt, user_content, max_tokens, temperature)

    last_error: Optional[str] = None
    backoff = INITIAL_BACKOFF_SECONDS

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = _create_completion(
                client, model, system_prompt, user_content, max_tokens,
                temperature, json_mode=True,
            )
            return _parse_response(response)

        except RateLimitError as exc:
            last_error = f"RateLimitError: {exc}"
            if _is_daily_cap_error(str(exc)):
                logger.warning("Groq daily token cap reached; falling back to Gemini")
                return _call_gemini(system_prompt, user_content, max_tokens, temperature)
            logger.warning(
                "Groq rate limit hit (attempt %d/%d), backing off %.1fs",
                attempt, MAX_RETRIES, backoff,
            )
            if attempt < MAX_RETRIES:
                time.sleep(backoff)
                backoff *= BACKOFF_MULTIPLIER
            continue

        except APITimeoutError as exc:
            last_error = f"APITimeoutError: {exc}"
            logger.warning(
                "Groq request timed out (attempt %d/%d), retrying",
                attempt, MAX_RETRIES,
            )
            if attempt < MAX_RETRIES:
                time.sleep(backoff)
                backoff *= BACKOFF_MULTIPLIER
            continue

        except APIStatusError as exc:
            if exc.status_code == 400 and "json_validate_failed" in str(exc):
                # Qwen can occasionally fail Groq's JSON-mode validation even
                # when the prompt explicitly requests JSON. Retry once without
                # JSON mode; _parse_response still validates the response.
                logger.warning(
                    "Groq JSON-mode validation failed; retrying once without JSON mode"
                )
                try:
                    response = _create_completion(
                        client, model, system_prompt, user_content, max_tokens,
                        temperature, json_mode=False,
                    )
                    return _parse_response(response)
                except APIError as fallback_exc:
                    return LLMCallResult(
                        success=False,
                        data=None,
                        error=(
                            "Groq JSON-mode validation failed and fallback request "
                            f"failed: {type(fallback_exc).__name__}: {fallback_exc}"
                        ),
                        raw_response=None,
                    )

            # 5xx server errors are transient and worth retrying.
            # 4xx (other than rate limit, handled above) are not — e.g. a
            # 400 means our request was malformed and retrying won't help.
            if 500 <= exc.status_code < 600 and attempt < MAX_RETRIES:
                last_error = f"APIStatusError {exc.status_code}: {exc}"
                logger.warning(
                    "Groq server error %d (attempt %d/%d), retrying",
                    exc.status_code, attempt, MAX_RETRIES,
                )
                time.sleep(backoff)
                backoff *= BACKOFF_MULTIPLIER
                continue
            else:
                return LLMCallResult(
                    success=False,
                    data=None,
                    error=f"APIStatusError {exc.status_code}: {exc}",
                    raw_response=None,
                )

        except APIError as exc:
            # Catch-all for other SDK-raised API errors. Not retried — if the
            # SDK itself is rejecting the request shape, retrying is futile.
            return LLMCallResult(
                success=False,
                data=None,
                error=f"APIError: {exc}",
                raw_response=None,
            )

    # Exhausted all retries
    return LLMCallResult(
        success=False,
        data=None,
        error=f"Exhausted {MAX_RETRIES} retries. Last error: {last_error}",
        raw_response=None,
    )


def _is_daily_cap_error(message: str) -> bool:
    """Differentiate Groq daily-cap errors from retryable per-minute limits."""
    normalized = message.lower()
    return any(marker in normalized for marker in _DAILY_CAP_MARKERS)


def _call_gemini(
    system_prompt: str,
    user_content: str,
    max_tokens: int,
    temperature: float,
) -> LLMCallResult:
    """Use Gemini only when the Groq primary provider is unavailable."""
    client = _get_gemini_client()
    if client is None:
        return LLMCallResult(
            success=False,
            data=None,
            error="Gemini fallback unavailable: GEMINI_API_KEY is not set or google-genai is not installed",
            raw_response=None,
            provider="gemini",
        )

    try:
        from google.genai import types

        response = client.models.generate_content(
            model=GEMINI_DEFAULT_MODEL,
            contents=f"{system_prompt}\n\n---\n\n{user_content}",
            config=types.GenerateContentConfig(
                max_output_tokens=max_tokens,
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
    except Exception as exc:  # Gemini SDK errors have several concrete types.
        return LLMCallResult(
            success=False,
            data=None,
            error=f"Gemini error: {type(exc).__name__}: {exc}",
            raw_response=None,
            provider="gemini",
        )

    raw_text = getattr(response, "text", "") or ""
    parsed = _parse_text_response(raw_text, provider="Gemini")
    parsed.provider = "gemini"
    return parsed


def _create_completion(
    client: Groq,
    model: str,
    system_prompt: str,
    user_content: str,
    max_tokens: int,
    temperature: float,
    *,
    json_mode: bool,
) -> Any:
    """Create one completion, optionally using Groq JSON Object Mode."""
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        # Prompts alone do not reliably prevent reasoning-capable models from
        # emitting prose before the JSON payload.
        kwargs["response_format"] = {"type": "json_object"}
    if _is_reasoning_model(model):
        kwargs["reasoning_effort"] = "none"
    return client.chat.completions.create(**kwargs)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _parse_response(response: Any) -> LLMCallResult:
    """
    Extract and parse the JSON content from a successful Groq API response.

    Separated from call_llm_json() so it's independently unit-testable with
    a fake response object — no network mocking required.
    """
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0

    if not response.choices:
        return LLMCallResult(
            success=False,
            data=None,
            error="Groq response contained no choices",
            raw_response=None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    raw_text = response.choices[0].message.content or ""
    return _parse_text_response(
        raw_text,
        provider="Groq",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def _parse_text_response(
    raw_text: str,
    *,
    provider: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> LLMCallResult:
    """Validate a provider's text response as a single JSON object."""

    if not raw_text.strip():
        return LLMCallResult(
            success=False,
            data=None,
            error=f"{provider} returned an empty response",
            raw_response=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    cleaned = _strip_markdown_fences(raw_text)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return LLMCallResult(
            success=False,
            data=None,
            error=f"{provider} JSONDecodeError: {exc}",
            raw_response=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    if not isinstance(data, dict):
        return LLMCallResult(
            success=False,
            data=None,
            error=f"{provider} returned {type(data).__name__}, expected a JSON object",
            raw_response=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    return LLMCallResult(
        success=True,
        data=data,
        error=None,
        raw_response=raw_text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


# Matches a ```json ... ``` or plain ``` ... ``` fence wrapping the whole response.
_FENCE_PATTERN = re.compile(
    r"^```(?:json)?\s*\n?(.*?)\n?```$",
    re.DOTALL,
)


def _strip_markdown_fences(text: str) -> str:
    """
    Models are instructed to output raw JSON, but qwen-2.5-coder and similar
    code-tuned models frequently wrap output in markdown code fences anyway
    (a habit from code-completion training data). Rather than fight this with
    prompt engineering alone, we defensively strip fences if present.

    Only strips a fence that wraps the ENTIRE response (anchored ^...$) to
    avoid mangling JSON that legitimately contains backtick characters in a
    string value (e.g. a comment that mentions inline code).
    """
    stripped = text.strip()
    match = _FENCE_PATTERN.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped
