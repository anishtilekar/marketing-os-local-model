"""Tests for the local Ollama text-generation client.

Uses an injected mock httpx transport (the same pattern as
``test_flux_schnell_client.py``) so nothing touches a real Ollama server.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest

from marketingos.exceptions.tool import ToolExecutionError
from marketingos.models.cost import CostLedger
from marketingos.services.cost_guard import CostGuard
from marketingos.tools.llm.ollama_client import (
    DEFAULT_MODEL,
    LOCAL_MAX_OUTPUT_TOKENS,
    OllamaClient,
)


class OllamaRecorder:
    """Mock transport capturing the request and returning a canned reply."""

    def __init__(self, *, response_text: str = "Hello from Phi-3.") -> None:
        self.request_body: dict[str, object] = {}
        self.url: str | None = None
        self.calls = 0
        self._response_text = response_text

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.url = str(request.url)
        self.request_body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": DEFAULT_MODEL,
                "response": self._response_text,
                "done": True,
                "prompt_eval_count": 12,
                "eval_count": 34,
            },
        )


def _guard() -> CostGuard:
    return CostGuard(CostLedger(max_budget=Decimal("100")), run_id=uuid4())


def _make_client(recorder: Callable[[httpx.Request], httpx.Response]) -> OllamaClient:
    return OllamaClient(
        cost_guard=_guard(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
    )


async def test_complete_returns_text() -> None:
    recorder = OllamaRecorder(response_text="the generated text")
    client = _make_client(recorder)

    text = await client.complete(system_prompt="You are helpful.", user_prompt="Hi")

    assert text == "the generated text"
    assert recorder.calls == 1


async def test_generate_sends_expected_request() -> None:
    recorder = OllamaRecorder()
    client = _make_client(recorder)

    await client.complete(system_prompt="sys", user_prompt="usr")

    body = recorder.request_body
    assert body["model"] == DEFAULT_MODEL
    assert body["system"] == "sys"
    assert body["prompt"] == "usr"
    assert body["stream"] is False
    assert body["format"] == "json"
    assert recorder.url is not None and recorder.url.endswith("/api/generate")


async def test_cost_is_always_zero() -> None:
    """Local CPU inference has no billing model — cost is never priced."""
    recorder = OllamaRecorder()
    client = _make_client(recorder)

    ledger = client.cost_guard.ledger
    await client.complete(system_prompt="sys", user_prompt="usr")

    assert len(ledger.entries) == 1
    assert ledger.entries[0].actual_cost == Decimal("0")


async def test_num_predict_capped_for_local_inference() -> None:
    """A hosted-API-sized max_tokens (8192) is clamped to a CPU-sane ceiling.

    Forwarding models.max_tokens verbatim as num_predict is what made the
    strategist step run for minutes and hit the request timeout.
    """
    recorder = OllamaRecorder()
    client = OllamaClient(
        cost_guard=_guard(),
        default_max_output_tokens=8192,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
    )

    await client.complete(system_prompt="sys", user_prompt="usr")

    options = recorder.request_body["options"]
    assert isinstance(options, dict)
    assert options["num_predict"] == LOCAL_MAX_OUTPUT_TOKENS


async def test_read_timeout_raises_actionable_message() -> None:
    """A read timeout must report the timeout, not an empty httpx message."""

    def _timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    client = OllamaClient(
        cost_guard=_guard(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_timeout)),
    )

    with pytest.raises(ToolExecutionError, match="timed out"):
        await client.complete(system_prompt="sys", user_prompt="usr")


async def test_connect_error_raises_actionable_message() -> None:
    def _refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = OllamaClient(
        cost_guard=_guard(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_refuse)),
    )

    with pytest.raises(ToolExecutionError, match="ollama serve"):
        await client.complete(system_prompt="sys", user_prompt="usr")


async def test_model_not_pulled_raises_with_pull_hint() -> None:
    def _not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404, json={"error": "model 'phi3:mini' not found, try pulling it first"}
        )

    client = OllamaClient(
        cost_guard=_guard(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_not_found)),
    )

    with pytest.raises(ToolExecutionError, match="ollama pull"):
        await client.complete(system_prompt="sys", user_prompt="usr")


async def test_empty_response_text_raises() -> None:
    def _empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": DEFAULT_MODEL, "response": ""})

    client = OllamaClient(
        cost_guard=_guard(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_empty)),
    )

    with pytest.raises(ToolExecutionError):
        await client.complete(system_prompt="sys", user_prompt="usr")


def test_base_url_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    default_client = OllamaClient(cost_guard=_guard())
    assert default_client._base_url == "http://localhost:11434"

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example.internal:9999")
    env_client = OllamaClient(cost_guard=_guard())
    assert env_client._base_url == "http://example.internal:9999"
