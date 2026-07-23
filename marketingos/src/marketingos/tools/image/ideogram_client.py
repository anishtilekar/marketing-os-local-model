"""Ideogram 4.0 image-generation tool (Together AI).

Wraps Together AI's image-generations REST endpoint serving
``ideogram/ideogram-4.0`` as a :class:`~marketingos.tools.base.Tool`
registered under the ``image_generation`` capability, satisfying
:class:`marketingos.agents.designer.ImageGenerationPort`. It drops into
``DesignerAgent(image_generator=...)`` with no agent change and is selected by
a one-line ``models.yaml`` edit (``image_provider: ideogram``) via
:mod:`marketingos.tools.factory`.

Same Together endpoint as :class:`~marketingos.tools.image.flux_schnell_client.
FluxSchnellClient` (one POST, ``httpx`` transport, injectable client for tests,
output normalized by the :class:`~marketingos.tools.image.compositor.Compositor`),
but shaped for Ideogram rather than FLUX:

* **No negative-prompt field.** Ideogram 4.0's architecture has no
  ``negative_prompt`` parameter, so — like the FLUX/Gemini paths — content to
  avoid is folded into the prompt text.
* **No step parameter.** Ideogram 4.0 manages its own rendering budget and
  rejects a ``steps`` field (unlike the SD-based providers), so one is sent only
  when explicitly configured.
* **URL response.** Ideogram returns a CDN ``url`` for the image (Together also
  supports inline ``b64_json``); this client handles either — decoding inline
  bytes when present, otherwise downloading the URL.
* **Fixed 2K dimension buckets.** Ideogram 4.0 renders only at a fixed set of
  large (2K-class) sizes, not arbitrary width/height, so the client maps the
  caller's aspect ratio to the nearest supported bucket and the ``Compositor``
  resizes the result down to the exact requested dimensions.

Auth is the same Together bearer token (``TOGETHER_API_KEY``) as the FLUX path.
Transient failures (429/500/503, transport errors) are retried with backoff and
in-flight requests are gated, mirroring ``FluxSchnellClient`` — cheap insurance
even though this model is not expected to rate-limit like FLUX schnell's free
serverless tier.
"""

from __future__ import annotations

import asyncio
import base64
import os
import random
from decimal import Decimal
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

import httpx
from loguru import logger

from marketingos.agents.designer import GeneratedImageRef
from marketingos.exceptions.tool import ToolConfigurationError, ToolExecutionError
from marketingos.models.cost import CostCategory
from marketingos.services.cost_guard import CostGuard
from marketingos.tools.base import Tool
from marketingos.tools.image.compositor import Compositor, ImageMediaType
from marketingos.tools.image.image_gen_client import (
    IMAGE_GENERATION,
    ImageGenerationRequest,
)

__all__ = [
    "IDEOGRAM_DEFAULT_MODEL",
    "TOGETHER_API_KEY_ENV",
    "IdeogramClient",
]

#: Ideogram 4.0 model id on Together AI.
IDEOGRAM_DEFAULT_MODEL: Final[str] = "ideogram/ideogram-4.0"

#: Environment variable holding the Together AI API key (shared with FLUX).
TOGETHER_API_KEY_ENV: Final[str] = "TOGETHER_API_KEY"

_API_URL: Final[str] = "https://api.together.xyz/v1/images/generations"

_DEFAULT_OUTPUT_DIR: Final[Path] = Path("data/cache/generated_images")

#: HTTP statuses worth retrying with backoff rather than failing the run.
_RETRYABLE_STATUSES: Final[frozenset[int]] = frozenset({429, 500, 503})

#: Ideogram 4.0 accepts only a fixed set of (large, 2K-class) dimension
#: buckets, not arbitrary width/height. The client maps the caller's requested
#: aspect ratio to the closest bucket and the Compositor then resizes the
#: result down to the exact requested size. This is a representative subset
#: covering the common social-media aspect ratios.
_SUPPORTED_DIMENSIONS: Final[tuple[tuple[int, int], ...]] = (
    (2048, 2048),  # 1:1 square
    (2240, 1792),  # 5:4 landscape
    (1792, 2240),  # 4:5 portrait
    (2496, 1664),  # 3:2 landscape
    (1664, 2496),  # 2:3 portrait
    (2560, 1440),  # 16:9 landscape
    (1440, 2560),  # 9:16 portrait
    (2880, 1440),  # 2:1 landscape
    (1440, 2880),  # 1:2 portrait
)

_EXTENSION_BY_MEDIA_TYPE: Final[dict[ImageMediaType, str]] = {
    ImageMediaType.PNG: ".png",
    ImageMediaType.JPEG: ".jpg",
    ImageMediaType.WEBP: ".webp",
}


def _nearest_supported_dimensions(width: int, height: int) -> tuple[int, int]:
    """Pick the supported bucket whose aspect ratio is closest to the request."""
    target = width / height if height else 1.0
    return min(
        _SUPPORTED_DIMENSIONS,
        key=lambda dims: abs((dims[0] / dims[1]) - target),
    )


class IdeogramClient(Tool[ImageGenerationRequest, GeneratedImageRef]):
    """Image generation via Ideogram 4.0 on Together AI, priced per image.

    Free-tier semantics carry over from the other hosted image clients: cost is
    a *rate* (``cost_per_image``), so configuring a USD price starts charging
    the ledger with no code change.
    """

    def __init__(
        self,
        *,
        cost_guard: CostGuard,
        api_key: str | None = None,
        model: str = IDEOGRAM_DEFAULT_MODEL,
        cost_per_image: Decimal = Decimal("0"),
        steps: int | None = None,
        output_dir: Path = _DEFAULT_OUTPUT_DIR,
        compositor: Compositor | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 5,
        retry_base_delay_seconds: float = 2.0,
        retry_max_delay_seconds: float = 30.0,
        max_concurrency: int = 4,
    ) -> None:
        """Initialise the client.

        Args:
            cost_guard: Guard enforcing the run's budget. Required.
            api_key: API key. Defaults to the ``TOGETHER_API_KEY`` environment
                variable (see ``.env.example``).
            model: Together model id to call.
            cost_per_image: Flat USD-or-ledger-currency price per generated
                image. Ideogram 4.0 is ~$0.06/image on Together.
            steps: Sampling steps. Ideogram 4.0 rejects this parameter, so it
                defaults to ``None`` (omitted); set it only for a model
                configuration that accepts one.
            output_dir: Local directory generated images are written to.
                Created on first use. Same default as the other image clients.
            compositor: Post-processor normalizing output to the exact
                requested dimensions/format. Defaults to a fresh ``Compositor``.
            http_client: Transport to use. Defaults to a client owned by this
                instance; tests inject one with a mock transport.
            timeout_seconds: Per-HTTP-request timeout (generation, download).
            max_retries: Retries for a transient failure (429/500/503 or a
                transport error) before giving up. ``0`` disables retrying.
            retry_base_delay_seconds: Base for exponential backoff when the
                provider supplies no ``Retry-After`` delay.
            retry_max_delay_seconds: Ceiling on any single backoff wait.
            max_concurrency: Most requests in flight at once (the DesignerAgent
                generates all post images concurrently).

        Raises:
            ToolConfigurationError: If no API key is available.
        """
        resolved_key = (
            api_key if api_key is not None else os.environ.get(TOGETHER_API_KEY_ENV)
        )
        if not resolved_key:
            raise ToolConfigurationError(
                f"No Together API key: pass api_key= or set "
                f"{TOGETHER_API_KEY_ENV} (see .env.example)."
            )
        self._api_key = resolved_key
        self._model = model
        self._cost_per_image = cost_per_image
        self._steps = steps
        self._output_dir = output_dir
        self._compositor = compositor or Compositor()
        self._cost_guard = cost_guard
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay_seconds
        self._retry_max_delay = retry_max_delay_seconds
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._logger = logger.bind(component="IdeogramClient", model=model)

    # -- Tool identity -------------------------------------------------------

    @property
    def name(self) -> str:
        """The model id, recorded as ``CostEntry.tool_name``."""
        return self._model

    @property
    def capability(self) -> str:
        """This tool provides ``image_generation``."""
        return IMAGE_GENERATION

    @property
    def provider(self) -> str:
        """Recorded as ``CostEntry.provider`` (Together AI hosts the model)."""
        return "together"

    @property
    def cost_category(self) -> CostCategory:
        """Spend here is image generation."""
        return CostCategory.IMAGE_GENERATION

    @property
    def input_schema(self) -> type[ImageGenerationRequest]:
        """The request model."""
        return ImageGenerationRequest

    @property
    def output_schema(self) -> type[GeneratedImageRef]:
        """The response model."""
        return GeneratedImageRef

    @property
    def cost_guard(self) -> CostGuard:
        """The guard consulted by :meth:`invoke` on every call."""
        return self._cost_guard

    # -- cost ----------------------------------------------------------------

    def cost_estimate(self, payload: ImageGenerationRequest) -> Decimal:
        """Flat per-image price; free tier is a rate of zero."""
        return self._cost_per_image

    # -- invocation ----------------------------------------------------------

    async def invoke(self, payload: ImageGenerationRequest) -> GeneratedImageRef:
        """Generate one image, normalize it to spec, and persist it locally.

        Budget enforcement is applied automatically by
        :meth:`marketingos.tools.base.Tool.__init_subclass__`, which wraps this
        method with the cost guard.

        Args:
            payload: The request to send.

        Returns:
            The normalized asset's reference, at exactly the requested
            dimensions and format.

        Raises:
            InsufficientBudgetError: If the call would exceed the budget.
            ToolExecutionError: If the request fails, the response carries no
                image, or the bytes can't be fetched/decoded/re-encoded.
        """
        gen_width, gen_height = _nearest_supported_dimensions(
            payload.width, payload.height
        )
        body: dict[str, Any] = {
            "model": self._model,
            "prompt": self._compose_prompt(payload),
            "width": gen_width,
            "height": gen_height,
            "n": 1,
            "response_format": "url",
        }
        if self._steps is not None:
            body["steps"] = self._steps

        data = await self._post_with_retry(body)
        raw_bytes = await self._image_bytes(data)

        normalized = await asyncio.to_thread(
            self._compositor.normalize,
            raw_bytes,
            width=payload.width,
            height=payload.height,
            media_type=payload.media_type,
        )
        asset_id = f"img_{uuid4().hex}"
        path = await self._persist(asset_id, normalized, media_type=payload.media_type)

        self._logger.bind(
            event="ideogram.generated",
            asset_id=asset_id,
            width=payload.width,
            height=payload.height,
            output_bytes=len(normalized),
        ).debug("Generated image")

        return GeneratedImageRef(
            asset_id=asset_id,
            uri=str(path),
            width=payload.width,
            height=payload.height,
            media_type=payload.media_type.value,
        )

    @staticmethod
    def _compose_prompt(payload: ImageGenerationRequest) -> str:
        """Fold the negative prompt into the sent text.

        Ideogram 4.0 has no negative-prompt field, so — like the FLUX/Gemini
        image paths — content to avoid is appended to the prompt as an explicit
        "avoid" instruction.
        """
        if not payload.negative_prompt.strip():
            return payload.prompt
        return f"{payload.prompt}\n\nAvoid: {payload.negative_prompt}."

    async def _post_with_retry(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST ``body`` to Together, retrying transient failures with backoff.

        In-flight requests are gated by a semaphore; a 429/500/503 or transport
        error is retried with exponential backoff (honouring ``Retry-After``)
        up to ``max_retries``, sleeping outside the gate so a waiting request
        frees its slot.

        Raises:
            ToolExecutionError: For a non-retryable status, or a transient one
                that survives every retry.
        """
        headers = {"Authorization": f"Bearer {self._api_key}"}
        for attempt in range(self._max_retries + 1):
            try:
                async with self._semaphore:
                    response = await self._client.post(
                        _API_URL, json=body, headers=headers
                    )
                    response.raise_for_status()
                    return response.json()  # type: ignore[no-any-return]
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in _RETRYABLE_STATUSES or attempt == self._max_retries:
                    raise ToolExecutionError(
                        f"Together returned {status} for model "
                        f"{self._model!r}: {exc.response.text[:500]}"
                    ) from exc
                delay = self._retry_delay(exc.response, attempt)
                self._logger.bind(
                    event="ideogram.retry",
                    status=status,
                    attempt=attempt + 1,
                    delay_seconds=round(delay, 2),
                ).warning("Transient Together error; backing off before retry")
                await asyncio.sleep(delay)
            except httpx.HTTPError as exc:
                if attempt == self._max_retries:
                    raise ToolExecutionError(
                        f"Together image request failed for model "
                        f"{self._model!r}: {exc}"
                    ) from exc
                delay = self._backoff(attempt) + random.uniform(0.0, 1.0)
                self._logger.bind(
                    event="ideogram.retry",
                    attempt=attempt + 1,
                    delay_seconds=round(delay, 2),
                ).warning("Transient Together transport error; backing off")
                await asyncio.sleep(delay)
        raise ToolExecutionError(  # pragma: no cover - loop returns or raises first
            f"Together image request failed for model {self._model!r}: "
            "retries exhausted"
        )

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        """Seconds to wait before the next attempt, capped and jittered."""
        retry_after = response.headers.get("Retry-After", "")
        base = float(retry_after) if retry_after.isdigit() else self._backoff(attempt)
        return min(base, self._retry_max_delay) + random.uniform(0.0, 1.0)

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff for ``attempt`` (0-indexed), capped."""
        return float(min(self._retry_base_delay * (2**attempt), self._retry_max_delay))

    async def _image_bytes(self, data: dict[str, Any]) -> bytes:
        """Return the generated image bytes, from inline b64 or a CDN URL.

        Raises:
            ToolExecutionError: If the response carries neither, or the URL
                download or base64 decode fails.
        """
        try:
            entry = data["data"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise ToolExecutionError(
                f"Together response contained no image data: {str(data)[:500]}"
            ) from exc
        if not isinstance(entry, dict):
            raise ToolExecutionError(
                f"Together response image entry was not an object: {str(data)[:500]}"
            )

        encoded = entry.get("b64_json")
        if encoded:
            try:
                return base64.b64decode(encoded)
            except (ValueError, TypeError) as exc:
                raise ToolExecutionError(
                    f"Together returned undecodable inline image data: {exc}"
                ) from exc

        url = entry.get("url")
        if url:
            return await self._download(str(url))

        raise ToolExecutionError(
            f"Together response carried no image url or b64_json: {str(data)[:500]}"
        )

    async def _download(self, image_url: str) -> bytes:
        """Fetch the generated image bytes from its CDN URL.

        Raises:
            ToolExecutionError: On HTTP failure or an empty body.
        """
        try:
            response = await self._client.get(image_url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ToolExecutionError(
                f"Could not download Ideogram image from {image_url!r}: {exc}"
            ) from exc
        if not response.content:
            raise ToolExecutionError(
                f"Ideogram image download from {image_url!r} was empty."
            )
        return response.content

    async def _persist(
        self, asset_id: str, image_bytes: bytes, *, media_type: ImageMediaType
    ) -> Path:
        """Write ``image_bytes`` to ``output_dir`` and return the file path."""
        extension = _EXTENSION_BY_MEDIA_TYPE[media_type]
        path = self._output_dir / f"{asset_id}{extension}"

        def _write() -> None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            path.write_bytes(image_bytes)

        await asyncio.to_thread(_write)
        return path

    # -- ImageGenerationPort adapter -----------------------------------------

    async def generate(
        self, *, prompt: str, negative_prompt: str, width: int, height: int
    ) -> GeneratedImageRef:
        """Render one image, satisfying ``ImageGenerationPort``.

        Args:
            prompt: The generation prompt.
            negative_prompt: Content to steer away from, folded into the prompt
                text (Ideogram 4.0 has no negative-prompt field).
            width: Exact target width in pixels.
            height: Exact target height in pixels.

        Returns:
            The normalized asset's reference.

        Raises:
            InsufficientBudgetError: If the call would exceed the budget.
            ToolExecutionError: If the request fails.
        """
        return await self.invoke(
            ImageGenerationRequest(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
            )
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()
