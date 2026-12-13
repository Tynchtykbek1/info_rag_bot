"""Structured LLM abstraction and lazy Google Gemini provider."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Protocol

from pydantic import BaseModel, ConfigDict

from .config import gemini_model, load_local_dotenv


GEMINI_MODEL_ENV = "MESSINA_GEMINI_MODEL"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

SELECTION_ERROR_CLASSES = (
    "rate_limit", "quota_exhausted", "timeout", "server_5xx", "invalid_key_or_model", "invalid_json", "other",
)


class StructuredResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answerable: bool
    answer: str | None
    cited_source_ids: list[str]
    reason: str


class LLMProvider(Protocol):
    def generate(self, system_instruction: str, user_prompt: str) -> StructuredResponse: ...


class LLMConfigurationError(RuntimeError):
    pass


class LLMProviderError(RuntimeError):
    pass


def classify_selection_error(exc: Exception) -> str:
    """Classify a wrapped Gemini failure without exposing provider diagnostics."""
    from httpx import TimeoutException

    error = exc.__cause__ if isinstance(exc, LLMProviderError) and exc.__cause__ else exc
    response = getattr(error, "response", None)
    code = (getattr(error, "code", None) or getattr(error, "status_code", None)
            or getattr(response, "status_code", None))
    status = getattr(error, "status", None)
    if isinstance(error, (TimeoutError, TimeoutException)) or code == 408 or status == "DEADLINE_EXCEEDED":
        return "timeout"
    if code == 402 or status in ("QUOTA_EXCEEDED", "QUOTA_EXHAUSTED"):
        return "quota_exhausted"
    if code == 429 or status == "RESOURCE_EXHAUSTED":
        # Gemini's minute and daily quota failures can share the same status code.
        details = f"{error} {getattr(error, 'details', '')}".lower()
        terminal = ("perday", "per day", "per_day", "daily", "monthly", "billing", "limit: 0",
                    "quota exhausted", "insufficient quota", "insufficient_quota", "quota_exhausted")
        return "quota_exhausted" if any(marker in details for marker in terminal) else "rate_limit"
    if code in (401, 403, 404) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED", "NOT_FOUND"):
        return "invalid_key_or_model"
    if code == 400 or isinstance(error, LLMConfigurationError):
        details = f"{error} {getattr(error, 'details', '')}".lower()
        if any(marker in details for marker in ("api key", "api_key", "model is", "model name", "invalid model",
                                                 "model not", "unsupported model")):
            return "invalid_key_or_model"
    if isinstance(code, int) and 500 <= code < 600:
        return "server_5xx"
    return "other"


class GeminiProvider:
    """Lazy structured-output Gemini client with bounded transient retries."""

    def __init__(
        self,
        model: str | None = None,
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        dotenv_path: str | Path | None = None,
    ) -> None:
        if timeout_seconds <= 0 or max_retries < 0:
            raise ValueError("invalid Gemini timeout or retry count")
        if dotenv_path is not None:
            load_local_dotenv(dotenv_path)
        self.model = model or gemini_model(DEFAULT_GEMINI_MODEL)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._sleep = sleep
        self._client: object | None = None

    @property
    def loaded(self) -> bool:
        return self._client is not None

    def _load_client(self) -> object:
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise LLMConfigurationError("GEMINI_API_KEY is not configured")
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise LLMConfigurationError(
                    "install the 'rag' optional dependencies to use Gemini"
                ) from exc
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
            )
        return self._client

    @staticmethod
    def _transient(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        return isinstance(exc, (TimeoutError, ConnectionError)) or code in {
            408, 429, 500, 502, 503, 504
        }

    def generate(self, system_instruction: str, user_prompt: str) -> StructuredResponse:
        client = self._load_client()
        from google.genai import types

        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(  # type: ignore[attr-defined]
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_json_schema=StructuredResponse.model_json_schema(),
                        max_output_tokens=1024,
                    ),
                )
                parsed = getattr(response, "parsed", None)
                if parsed is not None:
                    return StructuredResponse.model_validate(parsed)
                return StructuredResponse.model_validate_json(response.text)
            except Exception as exc:
                if self._transient(exc) and attempt < self.max_retries:
                    self._sleep(0.25 * (2**attempt))
                    continue
                if isinstance(exc, LLMConfigurationError):
                    raise
                raise LLMProviderError("Gemini request failed") from exc
        raise LLMProviderError("Gemini request failed")

    def generate_json(
        self, system_instruction: str, user_prompt: str, *, schema: dict, temperature: float,
    ) -> str:
        """Make one structured request and leave validation to the caller."""
        client = self._load_client()
        from google.genai import types

        try:
            response = client.models.generate_content(  # type: ignore[attr-defined]
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_json_schema=schema,
                    temperature=temperature,
                    max_output_tokens=2048,
                    thinking_config=(types.ThinkingConfig(thinking_budget=0)
                                     if "gemini-2.5-flash" in self.model else None),
                    http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
                ),
            )
            return response.text
        except Exception as exc:
            raise LLMProviderError("Gemini selection request failed") from exc
