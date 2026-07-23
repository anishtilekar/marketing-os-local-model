"""Leonardo AI image-generation tool (hosted, credit-metered).

Wraps Leonardo AI's REST image API as a
:class:`~marketingos.tools.base.Tool` registered under the
``image_generation`` capability, satisfying
:class:`marketingos.agents.designer.ImageGenerationPort`, so it drops into
``DesignerAgent(image_generator=...)`` with no agent change and is selected by
a one-line ``models.yaml`` edit (``image_provider: leonardo``) via
:mod:`marketingos.tools.factory`.

Unlike the single-POST providers (Gemini, Together/FLUX), Leonardo's API is
**asynchronous**: you POST a generation request, receive a ``generationId``,
then poll until the images are ready and download them from a CDN URL. This
client encapsulates that create → poll → download cycle behind the same
one-call ``generate(...)`` port the synchronous clients expose.

Credit budget — "maximum image generation"
-------------------------------------------
Leonardo's API bills *credits* (the free API tier grants a fixed number per
day — commonly 150). The credits a single generation costs scale with the
number of images, the resolution, the sampling steps, and premium pipelines
(Alchemy, PhotoReal, PromptMagic). To stretch the daily budget to the most
images, this client defaults to the *cheapest* useful settings:

* one image per call (``num_images = 1``);
* 512x512 — Stable Diffusion 1.5's native resolution and the smallest common
  size (the caller's exact dimensions are still guaranteed afterward by the
  :class:`~marketingos.tools.image.compositor.Compositor` pass);
* a lean sampling-step count (:data:`_DEFAULT_STEPS`);
* Alchemy / PhotoReal / PromptMagic **off**.

The create response reports the exact credits the generation drew
(``apiCreditCost``); this client logs it on every call so the real per-image
cost — and therefore how many images the daily budget yields — is observable
rather than guessed.

Auth
----
A bearer token from ``LEONARDO_API_KEY`` (a different key from Gemini's
``GEMINI_API_KEY`` or Together's ``TOGETHER_API_KEY``). Native
``negative_prompt`` support means, unlike the Gemini/FLUX paths, the negative
prompt is sent as a real field rather than folded into the prompt text.
"""

from __future__ import annotations

import asyncio
import os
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
    "LEONARDO_API_KEY_ENV",
    "LEONARDO_DEFAULT_MODEL",
    "LeonardoClient",
]

#: Default Leonardo platform model — DreamShaper v7, a Stable Diffusion 1.5
#: fine-tune that renders well at 512 and is inexpensive in credits (SDXL and
#: Phoenix models are 1024-native and cost more). Overridable via
#: ``models.default_image_model`` in ``models.yaml``.
LEONARDO_DEFAULT_MODEL: Final[str] = "ac614f96-1082-45bf-be9d-757f2d31c174"

#: Environment variable holding the Leonardo AI API key.
LEONARDO_API_KEY_ENV: Final[str] = "LEONARDO_API_KEY"

_BASE_URL: Final[str] = "https://cloud.leonardo.ai/api/rest/v1"
_CREATE_PATH: Final[str] = "/generations"
_GET_PATH: Final[str] = "/generations/{generation_id}"

_DEFAULT_OUTPUT_DIR: Final[Path] = Path("data/cache/generated_images")

#: Lean sampling-step count — enough for a usable image while keeping the
#: per-generation credit cost (and so the daily image count) economical.
_DEFAULT_STEPS: Final[int] = 15

#: Provider size constraints: multiples of 8, kept within an economical range
#: (512 is the cheapest useful size; anything larger only costs more credits).
_SIZE_GRID: Final[int] = 8
_MIN_SIZE: Final[int] = 512
_MAX_SIZE: Final[int] = 1024

#: Terminal Leonardo generation states.
_STATUS_COMPLETE: Final[str] = "COMPLETE"
_STATUS_FAILED: Final[str] = "FAILED"

_EXTENSION_BY_MEDIA_TYPE: Final[dict[ImageMediaType, str]] = {
    ImageMediaType.PNG: ".png",
    ImageMediaType.JPEG: ".jpg",
    ImageMediaType.WEBP: ".webp",
}


def _to_generation_size(value: int) -> int:
    """Round ``value`` to Leonardo's 8px grid within its economical bounds."""
    snapped = round(value / _SIZE_GRID) * _SIZE_GRID
    return max(_MIN_SIZE, min(_MAX_SIZE, snapped))


class LeonardoClient(Tool[ImageGenerationRequest, GeneratedImageRef]):
    """Image generation via Leonardo AI's async REST API, priced per image.

    Free tier is expressed as a *rate of zero* (``cost_per_image``), mirroring
    ``GeminiImageClient``/``FluxSchnellClient``: the moment a paid USD rate is
    configured, the cost ledger starts charging correctly with no code change.
    Leonardo's own credit spend is separate from that USD ledger; the credits a
    call consumed (``apiCreditCost``) are logged for observability.
    """

    def __init__(
        self,
        *,
        cost_guard: CostGuard,
        api_key: str | None = None,
        model: str = LEONARDO_DEFAULT_MODEL,
        cost_per_image: Decimal = Decimal("0"),
        steps: int = _DEFAULT_STEPS,
        alchemy: bool = False,
        output_dir: Path = _DEFAULT_OUTPUT_DIR,
        compositor: Compositor | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 30.0,
        poll_interval_seconds: float = 3.0,
        generation_timeout_seconds: float = 180.0,
    ) -> None:
        """Initialise the client.

        Args:
            cost_guard: Guard enforcing the run's budget. Required: see
                ``Tool.cost_guard``.
            api_key: API key. Defaults to the ``LEONARDO_API_KEY`` environment
                variable (see ``.env.example``).
            model: Leonardo model id (UUID) to call. Defaults to
                :data:`LEONARDO_DEFAULT_MODEL`.
            cost_per_image: Flat USD price per generated image recorded on the
                ledger. Zero on the free tier (Leonardo's own credit metering
                is tracked separately and logged, not billed here).
            steps: Sampling steps; fewer steps cost fewer credits.
            alchemy: Whether to enable Leonardo's Alchemy pipeline. Off by
                default because it markedly increases the credit cost per
                image — the opposite of maximising the daily image count.
            output_dir: Local directory generated images are written to.
                Created on first use. Same default as the other image clients,
                so downstream stages resolve assets with no extra wiring.
            compositor: Post-processor normalizing output to the exact
                requested dimensions/format. Defaults to a fresh ``Compositor``.
            http_client: Transport to use. Defaults to a client owned by this
                instance; tests inject one with a mock transport.
            timeout_seconds: Per-HTTP-request timeout (create, each poll,
                download).
            poll_interval_seconds: Delay between generation-status polls.
            generation_timeout_seconds: Overall ceiling on how long to wait for
                a generation to finish across all polls.

        Raises:
            ToolConfigurationError: If no API key is available.
        """
        resolved_key = (
            api_key if api_key is not None else os.environ.get(LEONARDO_API_KEY_ENV)
        )
        if not resolved_key:
            raise ToolConfigurationError(
                f"No Leonardo API key: pass api_key= or set "
                f"{LEONARDO_API_KEY_ENV} (see .env.example)."
            )
        self._api_key = resolved_key
        self._model = model
        self._cost_per_image = cost_per_image
        self._steps = max(1, steps)
        self._alchemy = alchemy
        self._output_dir = output_dir
        self._compositor = compositor or Compositor()
        self._cost_guard = cost_guard
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)
        self._poll_interval = poll_interval_seconds
        self._generation_timeout = generation_timeout_seconds
        self._logger = logger.bind(component="LeonardoClient", model=model)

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
        """Recorded as ``CostEntry.provider``."""
        return "leonardo"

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
        """Flat per-image USD price; free tier is a rate of zero."""
        return self._cost_per_image

    # cost_actual: inherited default (reuses cost_estimate) is correct — the
    # USD ledger has no post-hoc usage to reconcile; Leonardo credits are a
    # separate meter, logged rather than priced into the USD budget.

    # -- invocation ----------------------------------------------------------

    async def invoke(self, payload: ImageGenerationRequest) -> GeneratedImageRef:
        """Create a generation, wait for it, download and normalize the image.

        Budget enforcement is applied automatically by
        :meth:`marketingos.tools.base.Tool.__init_subclass__`, which wraps this
        method with the cost guard, so the request is priced and authorised
        before it is sent and recorded after it succeeds.

        Args:
            payload: The request to send.

        Returns:
            The normalized asset's reference, at exactly the requested
            dimensions and format.

        Raises:
            InsufficientBudgetError: If the call would exceed the budget.
                Raised by the decorator, before any request is sent.
            ToolExecutionError: If any API call fails, the generation fails or
                never completes in time, or the image can't be downloaded,
                decoded, or re-encoded.
        """
        generation_id, credit_cost = await self._create_generation(payload)
        image_url = await self._await_image_url(generation_id)
        raw_bytes = await self._download(image_url)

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
            event="leonardo.generated",
            asset_id=asset_id,
            generation_id=generation_id,
            api_credit_cost=credit_cost,
            width=payload.width,
            height=payload.height,
            output_bytes=len(normalized),
        ).info("Generated image")

        return GeneratedImageRef(
            asset_id=asset_id,
            uri=str(path),
            width=payload.width,
            height=payload.height,
            media_type=payload.media_type.value,
        )

    # -- Leonardo API steps --------------------------------------------------

    async def _create_generation(
        self, payload: ImageGenerationRequest
    ) -> tuple[str, int | None]:
        """POST a generation and return ``(generationId, apiCreditCost)``.

        Raises:
            ToolExecutionError: On HTTP failure or a response missing the job.
        """
        body: dict[str, Any] = {
            "prompt": payload.prompt,
            "modelId": self._model,
            "width": _to_generation_size(payload.width),
            "height": _to_generation_size(payload.height),
            "num_images": 1,
            "num_inference_steps": self._steps,
            "alchemy": self._alchemy,
            "photoReal": False,
            "promptMagic": False,
            "public": False,
        }
        if payload.negative_prompt.strip():
            body["negative_prompt"] = payload.negative_prompt
        data = await self._post_json(f"{_BASE_URL}{_CREATE_PATH}", body)

        job = data.get("sdGenerationJob") if isinstance(data, dict) else None
        generation_id = job.get("generationId") if isinstance(job, dict) else None
        if not generation_id:
            raise ToolExecutionError(
                f"Leonardo create-generation response carried no generationId: "
                f"{str(data)[:500]}"
            )
        credit_cost = job.get("apiCreditCost") if isinstance(job, dict) else None
        return str(generation_id), credit_cost

    async def _await_image_url(self, generation_id: str) -> str:
        """Poll the generation until an image URL is ready, or fail out.

        Raises:
            ToolExecutionError: If the generation reports ``FAILED``, yields no
                image, or does not complete within
                ``generation_timeout_seconds``.
        """
        url = f"{_BASE_URL}{_GET_PATH.format(generation_id=generation_id)}"
        deadline = asyncio.get_running_loop().time() + self._generation_timeout
        while True:
            data = await self._get_json(url)
            record = data.get("generations_by_pk") if isinstance(data, dict) else None
            status = record.get("status") if isinstance(record, dict) else None
            if status == _STATUS_FAILED:
                raise ToolExecutionError(
                    f"Leonardo generation {generation_id} failed: {str(data)[:500]}"
                )
            if status == _STATUS_COMPLETE:
                return self._extract_image_url(record, generation_id)
            if asyncio.get_running_loop().time() >= deadline:
                raise ToolExecutionError(
                    f"Leonardo generation {generation_id} did not complete within "
                    f"{self._generation_timeout:.0f}s (last status {status!r})."
                )
            await asyncio.sleep(self._poll_interval)

    @staticmethod
    def _extract_image_url(record: Any, generation_id: str) -> str:
        """Pull the first generated image URL from a completed generation.

        Raises:
            ToolExecutionError: If the completed generation has no image URL.
        """
        images = record.get("generated_images") if isinstance(record, dict) else None
        first = images[0] if isinstance(images, list) and images else None
        image_url = first.get("url") if isinstance(first, dict) else None
        if not image_url:
            raise ToolExecutionError(
                f"Leonardo generation {generation_id} completed with no image "
                f"URL: {str(record)[:500]}"
            )
        return str(image_url)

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
                f"Could not download Leonardo image from {image_url!r}: {exc}"
            ) from exc
        if not response.content:
            raise ToolExecutionError(
                f"Leonardo image download from {image_url!r} was empty."
            )
        return response.content

    # -- HTTP helpers --------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "authorization": f"Bearer {self._api_key}",
            "accept": "application/json",
            "content-type": "application/json",
        }

    async def _post_json(self, url: str, body: dict[str, Any]) -> Any:
        """POST ``body`` and return the parsed JSON, mapping errors to ours."""
        try:
            response = await self._client.post(url, json=body, headers=self._headers())
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ToolExecutionError(
                f"Leonardo returned {exc.response.status_code} for model "
                f"{self._model!r}: {exc.response.text[:500]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolExecutionError(
                f"Leonardo request to {url!r} failed: {exc}"
            ) from exc

    async def _get_json(self, url: str) -> Any:
        """GET ``url`` and return the parsed JSON, mapping errors to ours."""
        try:
            response = await self._client.get(url, headers=self._headers())
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ToolExecutionError(
                f"Leonardo returned {exc.response.status_code} polling {url!r}: "
                f"{exc.response.text[:500]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolExecutionError(
                f"Leonardo poll request to {url!r} failed: {exc}"
            ) from exc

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

        Delegates to :meth:`invoke`, so the agent path is budget-enforced
        exactly like the tool path.

        Args:
            prompt: The generation prompt.
            negative_prompt: Content to steer away from — Leonardo has a native
                negative-prompt field, so this is sent as a real constraint.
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
