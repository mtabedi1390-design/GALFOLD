"""SenseNova international OpenAI-compatible Chat Completions adapter.

Credentials are read from the operating-system credential store at call time.
Provider error bodies and exception messages are deliberately never returned.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import keyring


KEYRING_SERVICE = "GALFOLD_MODEL_MESH"
KEYRING_USERNAME = "SENSENOVA_API_KEY"
DEFAULT_BASE_URL = "https://token.sensenova.ai/v1"
DEFAULT_MODEL_ID = "sensenova-6.8-flash-lite"


@dataclass(frozen=True)
class SenseNovaConfig:
    model_id: str = DEFAULT_MODEL_ID
    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: float = 30.0
    max_output_tokens: int = 32

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be empty")
        if not self.base_url.startswith("https://"):
            raise ValueError("base_url must use HTTPS")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")


@dataclass(frozen=True)
class SenseNovaResult:
    ok: bool
    model_id: str
    status_code: int | None
    latency_ms: float
    error: str | None = None
    content: str | None = None
    diagnostics: dict[str, Any] | None = None


class SenseNovaInternationalAdapter:
    """One-shot API adapter. It does not retry failed requests."""

    def __init__(self, config: SenseNovaConfig | None = None) -> None:
        self.config = config or SenseNovaConfig()

    def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int | None = None) -> SenseNovaResult:
        started = time.perf_counter()
        model_id = self.config.model_id
        token_limit = max_output_tokens if max_output_tokens is not None else self.config.max_output_tokens
        if token_limit < 1:
            raise ValueError("max_output_tokens must be positive")
        try:
            api_key = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        except Exception:
            return self._failure(model_id, None, started, "credential_store_error")
        if not api_key:
            return self._failure(model_id, None, started, "credential_not_configured")

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload = json.dumps({
            "model": model_id,
            "messages": messages,
            "max_tokens": token_limit,
        }).encode("utf-8")
        request = Request(
            url,
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.config.timeout_seconds) as response:
                status = response.status
                content_type = response.headers.get("Content-Type")
                response_bytes = response.read()
            if not 200 <= status < 300:
                return self._failure(model_id, status, started, "http_error", {"content_type": content_type})
            try:
                body: Any = json.loads(response_bytes)
            except (ValueError, UnicodeDecodeError):
                diagnostic = {
                    "content_type": content_type,
                    "json_parse_success": False,
                    "top_level_keys": None,
                    "response_object_type": None,
                    "returned_model_id": None,
                    "choices_count": None,
                    "first_choice_keys": None,
                    "message_keys": None,
                    "content_data_type": None,
                    "content_length": None,
                    "finish_reason": None,
                    "usage_field_names": None,
                    "usage_token_counts": None,
                }
                return self._failure(model_id, status, started, "invalid_json", diagnostic)
            return self._interpret_response(body, model_id, status, content_type, started, api_key)
        except HTTPError as exc:
            content_type = exc.headers.get("Content-Type") if exc.headers else None
            return self._failure(model_id, exc.code, started, self._http_error_kind(exc.code), {"content_type": content_type})
        except (TimeoutError, URLError):
            return self._failure(model_id, None, started, "transport_error")
        except Exception:
            # Avoid exposing exception text, which may contain request details.
            return self._failure(model_id, None, started, "transport_error")

    @staticmethod
    def _http_error_kind(status_code: int) -> str:
        if status_code in (401, 403):
            return "authentication_error"
        if status_code == 429:
            return "rate_limited"
        if status_code == 404:
            return "endpoint_or_model_error"
        return "http_error"

    @classmethod
    def _interpret_response(
        cls, body: Any, requested_model: str, status: int, content_type: str | None,
        started: float, api_key: str,
    ) -> SenseNovaResult:
        def safe(value: Any) -> str | None:
            if not isinstance(value, str):
                return None
            return value.replace(api_key, "[redacted]") if api_key else value

        if not isinstance(body, dict):
            diagnostic = {
                "content_type": content_type,
                "json_parse_success": True,
                "top_level_keys": [],
                "response_object_type": None,
                "json_value_type": type(body).__name__,
                "returned_model_id": None,
                "choices_count": None,
                "first_choice_keys": [],
                "message_keys": [],
                "content_data_type": type(body).__name__,
                "content_length": None,
                "finish_reason": None,
                "usage_field_names": [],
                "usage_token_counts": {},
            }
            return cls._failure(requested_model, status, started, "unexpected_response_schema", diagnostic)

        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        reasoning = message.get("reasoning") if isinstance(message, dict) else None
        finish = choice.get("finish_reason") if isinstance(choice, dict) else None
        usage = body.get("usage")
        token_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        counts = {
            field: usage[field]
            for field in token_fields
            if isinstance(usage, dict) and isinstance(usage.get(field), (int, float))
        }
        diagnostic = {
            "content_type": safe(content_type),
            "json_parse_success": True,
            "top_level_keys": sorted(safe(k) for k in body.keys() if isinstance(k, str)),
            "response_object_type": safe(body.get("object")),
            "json_value_type": "object",
            "returned_model_id": safe(body.get("model")),
            "choices_count": len(choices) if isinstance(choices, list) else None,
            "first_choice_keys": sorted(safe(k) for k in choice.keys() if isinstance(k, str)) if isinstance(choice, dict) else [],
            "message_keys": sorted(safe(k) for k in message.keys() if isinstance(k, str)) if isinstance(message, dict) else [],
            "content_data_type": type(content).__name__ if content is not None else "null",
            "content_length": len(content) if isinstance(content, str) else None,
            "finish_reason": safe(finish),
            "usage_field_names": sorted(safe(k) for k in usage.keys() if isinstance(k, str)) if isinstance(usage, dict) else [],
            "usage_token_counts": counts,
            "reasoning_present": isinstance(reasoning, str) and bool(reasoning),
        }
        if not isinstance(choices, list):
            outcome = "unexpected_response_schema"
        elif not choices:
            outcome = "empty_choices"
        elif not isinstance(choice, dict) or not isinstance(message, dict):
            outcome = "unexpected_response_schema"
        elif finish == "length":
            outcome = "token_limit_reached"
        elif not isinstance(content, str) or not content:
            outcome = "reasoning_only_or_truncated" if diagnostic["reasoning_present"] else "empty_content"
        else:
            outcome = "valid_completion"

        if outcome == "valid_completion":
            return SenseNovaResult(True, requested_model, status, cls._latency(started), content=content, diagnostics=diagnostic)
        return cls._failure(requested_model, status, started, outcome, diagnostic)

    @staticmethod
    def _latency(started: float) -> float:
        return round((time.perf_counter() - started) * 1000.0, 2)

    @classmethod
    def _failure(
        cls, model_id: str, status: int | None, started: float, error: str,
        diagnostics: dict[str, Any] | None = None,
    ) -> SenseNovaResult:
        return SenseNovaResult(False, model_id, status, cls._latency(started), error=error, diagnostics=diagnostics)
