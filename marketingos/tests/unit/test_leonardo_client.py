"""Tests for the Leonardo AI image client.

Uses an injected mock httpx transport (same pattern as the FLUX/Gemini client
tests) so nothing touches the network. The mock dispatches on method + URL to
emulate Leonardo's async create -> poll -> download cycle.
"""

from __future__ import annotations

import io
import json
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from marketingos.exceptions.tool import ToolConfigurationError, ToolExecutionError
from marketingos.models.cost import CostLedger
from marketingos.services.cost_guard import CostGuard
from marketingos.tools.image.leonardo_client import (
    LEONARDO_DEFAULT_MODEL,
    LeonardoClient,
)

_IMAGE_URL = "https://cdn.leonardo.ai/test/generated.png"
_GEN_ID = "gen-123"


def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    """Return real PNG bytes the Compositor can open."""
    image = Image.new("RGB", (width, height), (10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class LeonardoRecorder:
    """Mock transport emulating create -> poll -> download."""

    def __init__(self, *, poll_statuses: list[str] | None = None) -> None:
        self.create_body: dict[str, object] = {}
        self.authorization: str | None = None
        self.calls: list[tuple[str, str]] = []
        self._statuses = list(poll_statuses or ["COMPLETE"])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, url = request.method, str(request.url)
        self.calls.append((method, url))
        if method == "POST" and url.endswith("/generations"):
            self.authorization = request.headers.get("authorization")
            self.create_body = json.loads(request.content)
            return httpx.Response(
                200,
                json={"sdGenerationJob": {"generationId": _GEN_ID, "apiCreditCost": 5}},
            )
        if method == "GET" and f"/generations/{_GEN_ID}" in url:
            status = (
                self._statuses.pop(0) if len(self._statuses) > 1 else self._statuses[0]
            )
            record: dict[str, object] = {"status": status}
            if status == "COMPLETE":
                record["generated_images"] = [{"url": _IMAGE_URL}]
            return httpx.Response(200, json={"generations_by_pk": record})
        if method == "GET" and url == _IMAGE_URL:
            return httpx.Response(200, content=_png_bytes())
        return httpx.Response(404, json={"error": f"unexpected {method} {url}"})


def _guard() -> CostGuard:
    return CostGuard(CostLedger(max_budget=Decimal("100")), run_id=uuid4())


def _make_client(tmp_path: Path, recorder: LeonardoRecorder) -> LeonardoClient:
    return LeonardoClient(
        cost_guard=_guard(),
        api_key="test-key",
        output_dir=tmp_path,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
        poll_interval_seconds=0.001,
        generation_timeout_seconds=5.0,
    )


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEONARDO_API_KEY", raising=False)
    with pytest.raises(ToolConfigurationError):
        LeonardoClient(cost_guard=_guard())


async def test_generate_returns_exact_dimensions(tmp_path: Path) -> None:
    recorder = LeonardoRecorder()
    client = _make_client(tmp_path, recorder)

    ref = await client.generate(
        prompt="a red running shoe", negative_prompt="blurry", width=512, height=512
    )

    assert ref.width == 512
    assert ref.height == 512
    assert ref.media_type == "image/png"
    assert Path(ref.uri).exists()


async def test_generate_sends_cheap_settings(tmp_path: Path) -> None:
    recorder = LeonardoRecorder()
    client = _make_client(tmp_path, recorder)

    await client.generate(prompt="a cat", negative_prompt="dogs", width=512, height=512)

    assert recorder.authorization == "Bearer test-key"
    body = recorder.create_body
    assert body["modelId"] == LEONARDO_DEFAULT_MODEL
    assert body["num_images"] == 1
    # Maximum-images defaults: premium pipelines off.
    assert body["alchemy"] is False
    assert body["photoReal"] is False
    assert isinstance(body["num_inference_steps"], int)
    # Native negative-prompt field (not folded into the prompt).
    assert body["negative_prompt"] == "dogs"


async def test_omits_negative_prompt_when_blank(tmp_path: Path) -> None:
    recorder = LeonardoRecorder()
    client = _make_client(tmp_path, recorder)

    await client.generate(prompt="a cat", negative_prompt="", width=512, height=512)

    assert "negative_prompt" not in recorder.create_body


async def test_polls_until_complete(tmp_path: Path) -> None:
    recorder = LeonardoRecorder(poll_statuses=["PENDING", "PENDING", "COMPLETE"])
    client = _make_client(tmp_path, recorder)

    ref = await client.generate(
        prompt="a cat", negative_prompt="", width=512, height=512
    )

    assert Path(ref.uri).exists()
    gets = [
        c for c in recorder.calls if c[0] == "GET" and f"/generations/{_GEN_ID}" in c[1]
    ]
    assert len(gets) == 3  # two PENDING polls, then COMPLETE


async def test_failed_generation_raises(tmp_path: Path) -> None:
    recorder = LeonardoRecorder(poll_statuses=["FAILED"])
    client = _make_client(tmp_path, recorder)

    with pytest.raises(ToolExecutionError, match="failed"):
        await client.generate(prompt="x", negative_prompt="", width=512, height=512)


async def test_missing_generation_id_raises(tmp_path: Path) -> None:
    def _no_job(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"sdGenerationJob": {}})

    client = LeonardoClient(
        cost_guard=_guard(),
        api_key="test-key",
        output_dir=tmp_path,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_no_job)),
    )

    with pytest.raises(ToolExecutionError, match="generationId"):
        await client.generate(prompt="x", negative_prompt="", width=512, height=512)
