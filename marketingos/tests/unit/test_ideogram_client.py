"""Tests for the Ideogram 4.0 (Together AI) image client.

Uses an injected mock httpx transport (same pattern as the FLUX/Leonardo tests)
so nothing touches the network. Ideogram returns a CDN URL, so the mock serves
both the generation POST and the image download.
"""

from __future__ import annotations

import base64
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
from marketingos.tools.image.ideogram_client import (
    IDEOGRAM_DEFAULT_MODEL,
    IdeogramClient,
)

_IMAGE_URL = "https://cdn.together.ai/test/ideogram.png"


def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    image = Image.new("RGB", (width, height), (30, 40, 50))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class IdeogramRecorder:
    """Mock transport: POST returns a url entry, GET serves the image bytes."""

    def __init__(self, *, inline_b64: bool = False) -> None:
        self.request_body: dict[str, object] = {}
        self.authorization: str | None = None
        self.calls: list[tuple[str, str]] = []
        self._inline_b64 = inline_b64

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, url = request.method, str(request.url)
        self.calls.append((method, url))
        if method == "POST" and url.endswith("/images/generations"):
            self.authorization = request.headers.get("Authorization")
            self.request_body = json.loads(request.content)
            if self._inline_b64:
                encoded = base64.b64encode(_png_bytes()).decode("ascii")
                return httpx.Response(200, json={"data": [{"b64_json": encoded}]})
            return httpx.Response(200, json={"data": [{"url": _IMAGE_URL}]})
        if method == "GET" and url == _IMAGE_URL:
            return httpx.Response(200, content=_png_bytes())
        return httpx.Response(404, json={"error": f"unexpected {method} {url}"})


def _guard() -> CostGuard:
    return CostGuard(CostLedger(max_budget=Decimal("100")), run_id=uuid4())


def _make_client(tmp_path: Path, recorder: IdeogramRecorder) -> IdeogramClient:
    return IdeogramClient(
        cost_guard=_guard(),
        api_key="test-key",
        output_dir=tmp_path,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
    )


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
    with pytest.raises(ToolConfigurationError):
        IdeogramClient(cost_guard=_guard())


async def test_generate_downloads_url_and_normalizes(tmp_path: Path) -> None:
    recorder = IdeogramRecorder()
    client = _make_client(tmp_path, recorder)

    ref = await client.generate(
        prompt="a poster that says HELLO in bold letters",
        negative_prompt="blurry",
        width=1024,
        height=1024,
    )

    assert ref.width == 1024
    assert ref.height == 1024
    assert ref.media_type == "image/png"
    assert Path(ref.uri).exists()
    # It POSTed the generation, then GET-downloaded the CDN url.
    assert any(c[0] == "POST" for c in recorder.calls)
    assert (("GET", _IMAGE_URL)) in recorder.calls


async def test_generate_accepts_inline_b64(tmp_path: Path) -> None:
    recorder = IdeogramRecorder(inline_b64=True)
    client = _make_client(tmp_path, recorder)

    ref = await client.generate(prompt="x", negative_prompt="", width=512, height=512)

    assert Path(ref.uri).exists()
    # No download needed when the response is inline.
    assert not any(c[0] == "GET" for c in recorder.calls)


async def test_sends_ideogram_shaped_request(tmp_path: Path) -> None:
    recorder = IdeogramRecorder()
    client = _make_client(tmp_path, recorder)

    await client.generate(prompt="a cat", negative_prompt="dogs", width=512, height=512)

    assert recorder.authorization == "Bearer test-key"
    body = recorder.request_body
    assert body["model"] == IDEOGRAM_DEFAULT_MODEL
    assert body["n"] == 1
    assert body["response_format"] == "url"
    # 512x512 (1:1) maps to Ideogram's nearest supported bucket, 2048x2048.
    assert (body["width"], body["height"]) == (2048, 2048)
    # Ideogram 4.0 rejects a steps parameter, so it must be omitted.
    assert "steps" not in body
    # No native negative-prompt field: it's folded into the prompt text.
    assert "negative_prompt" not in body
    assert "Avoid: dogs" in str(body["prompt"])


async def test_retries_on_429_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(
        "marketingos.tools.image.ideogram_client.asyncio.sleep", _no_sleep
    )

    state = {"posts": 0}

    def _rate_limited_then_ok(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            state["posts"] += 1
            if state["posts"] == 1:
                return httpx.Response(429, json={"error": {"type": "rate_limit"}})
            return httpx.Response(200, json={"data": [{"url": _IMAGE_URL}]})
        return httpx.Response(200, content=_png_bytes())

    client = IdeogramClient(
        cost_guard=_guard(),
        api_key="test-key",
        output_dir=tmp_path,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(_rate_limited_then_ok)
        ),
    )

    ref = await client.generate(prompt="x", negative_prompt="", width=512, height=512)

    assert state["posts"] == 2  # one 429, then a successful retry
    assert Path(ref.uri).exists()


async def test_raises_on_no_image(tmp_path: Path) -> None:
    def _empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{}]})

    client = IdeogramClient(
        cost_guard=_guard(),
        api_key="test-key",
        output_dir=tmp_path,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_empty)),
    )

    with pytest.raises(ToolExecutionError):
        await client.generate(prompt="x", negative_prompt="", width=512, height=512)
