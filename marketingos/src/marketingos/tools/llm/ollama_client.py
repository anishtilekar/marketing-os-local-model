"""Ollama text-generation tool (local, zero-cost inference).

Wraps a local Ollama server's REST API (``/api/generate``) as a
:class:`~marketingos.tools.base.Tool` registered under the
``text_generation`` capability, defaulting to ``phi3:mini`` — Microsoft's
Phi-3 Mini (3.8B), chosen because it is small enough to run at usable speed
on CPU-only, 16 GB-RAM hardware while still following instructions well
enough for the structured JSON prompts every agent in this pipeline sends.

Setup (one-time, on the machine that runs the backend)
--------------------------------------------------------
1. Install Ollama: https://ollama.com/download
2. Start the server (``ollama serve``, or it's already running as a
   background service on most installs).
3. Pull the model once: ``ollama pull phi3:mini``.
4. Set ``llm_provider: ollama`` in ``config/models.yaml`` (already the
   default on the ``local-model`` branch).

No API key, no network egress, no per-token billing — Ollama's HTTP API is
local-only (``http://localhost:11434`` by default), so this client needs
none of ``GeminiClient``'s API-key handling. Cost is unconditionally zero:
unlike a hosted free tier (which can start charging the moment a rate is
configured), there is no billing model for your own CPU cycles to ever
switch on.

Same call shape as :class:`~marketingos.tools.llm.gemini_client.GeminiClient`
-------------------------------------------------------------------------------
:meth:`invoke` is the tool-shaped entry point; :meth:`complete` is the thin
adapter satisfying ``LanguageModelPort`` that agents already depend on. Both
routes are budget-enforced (trivially, since the estimate is always zero),
keeping this a drop-in swap for ``GeminiClient`` with a one-line config edit
in :mod:`marketingos.tools.factory` — no agent code changes.
"""

from __future__ import annotations

import os
from decimal import Decimal
from typing import Any, Final

import httpx
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from marketingos.exceptions.tool import ToolExecutionError
from marketingos.models.cost import CostCategory
from marketingos.services.cost_guard import CostGuard
from marketingos.tools.base import Tool

__all__ = [
    "DEFAULT_MODEL",
    "LOCAL_MAX_OUTPUT_TOKENS",
    "OLLAMA_BASE_URL_ENV",
    "OllamaClient",
    "OllamaRequest",
    "OllamaResponse",
    "TEXT_GENERATION",
]

#: Capability key under which this tool registers.
TEXT_GENERATION: Final[str] = "text_generation"

#: Ollama's tag for Phi-3 Mini (3.8B instruct) — small enough for CPU-only,
#: 16 GB-RAM inference at usable speed.
DEFAULT_MODEL: Final[str] = "phi3:mini"

#: Hard ceiling on ``num_predict`` for local CPU inference. ``models.max_tokens``
#: is tuned for a hosted API's throughput (e.g. 8192); handing that straight to
#: a CPU-only model as its generation length makes a single structured-JSON call
#: run for many minutes and blow the request timeout — which is exactly how the
#: strategist step failed. Every agent's JSON output fits comfortably under this
#: bound, so the client clamps ``default_max_output_tokens`` to it.
LOCAL_MAX_OUTPUT_TOKENS: Final[int] = 2048

#: Environment variable overriding where the local Ollama server listens.
OLLAMA_BASE_URL_ENV: Final[str] = "OLLAMA_BASE_URL"

_DEFAULT_BASE_URL: Final[str] = "http://localhost:11434"


class OllamaRequest(BaseModel):
    """One text-generation request."""

    model_config = ConfigDict(frozen=True)

    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=2048, gt=0)


class OllamaResponse(BaseModel):
    """One text-generation result, with Ollama's reported token counts."""

    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class OllamaClient(Tool[OllamaRequest, OllamaResponse]):
    """Text generation via a local Ollama server, unconditionally free.

    Still participates in the cost guard and ledger like every other tool
    (see ``Tool.__init_subclass__``) — every call records a ``Decimal("0")``
    entry, keeping the ledger a complete account of every call the run made,
    local or paid.
    """

    def __init__(
        self,
        *,
        cost_guard: CostGuard,
        base_url: str | None = None,
        model: str = DEFAULT_MODEL,
        default_max_output_tokens: int = 2048,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 600.0,
    ) -> None:
        """Initialise the client.

        Args:
            cost_guard: Guard enforcing the run's budget. Required: without
                it :meth:`invoke` fails closed, so a client cannot be built
                that skips the ledger.
            base_url: Where the local Ollama server listens. Defaults to the
                ``OLLAMA_BASE_URL`` environment variable, then
                ``http://localhost:11434``.
            model: Ollama model tag to call (must already be pulled).
            default_max_output_tokens: Requested generation length, clamped
                to :data:`LOCAL_MAX_OUTPUT_TOKENS`. Callers typically pass the
                shared ``models.max_tokens`` setting (tuned for a hosted API's
                speed, e.g. 8192); forwarding that verbatim as ``num_predict``
                makes CPU inference run for minutes and time out, so it is
                capped here.
            http_client: Transport to use. Defaults to a client owned by
                this instance; tests inject one with a mock transport.
            timeout_seconds: Per-request timeout. CPU inference is slower than
                a hosted API — even the clamped generation length can take a
                few minutes on the first call after the model is loaded into
                memory — so the default is generous. A request that exceeds it
                raises an actionable :class:`ToolExecutionError`.
        """
        resolved_base_url = (
            base_url
            if base_url is not None
            else os.environ.get(OLLAMA_BASE_URL_ENV, _DEFAULT_BASE_URL)
        )
        self._base_url = resolved_base_url.rstrip("/")
        self._model = model
        # Clamp to a local-sane ceiling: models.max_tokens (e.g. 8192) is a
        # hosted-API throughput knob, and using it as num_predict makes CPU
        # inference run for many minutes and time out. See LOCAL_MAX_OUTPUT_TOKENS.
        self._default_max_output_tokens = min(
            default_max_output_tokens, LOCAL_MAX_OUTPUT_TOKENS
        )
        self._timeout_seconds = timeout_seconds
        self._cost_guard = cost_guard
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)
        self._logger = logger.bind(component="OllamaClient", model=model)
        if self._default_max_output_tokens < default_max_output_tokens:
            self._logger.bind(
                event="ollama.num_predict.capped",
                requested=default_max_output_tokens,
                capped_to=self._default_max_output_tokens,
            ).debug("Capped generation length for local CPU inference")

    # -- Tool identity -------------------------------------------------------

    @property
    def name(self) -> str:
        """The model tag, recorded as ``CostEntry.tool_name``."""
        return self._model

    @property
    def capability(self) -> str:
        """This tool provides ``text_generation``."""
        return TEXT_GENERATION

    @property
    def provider(self) -> str:
        """Recorded as ``CostEntry.provider``."""
        return "ollama"

    @property
    def cost_category(self) -> CostCategory:
        """Spend here is language-model generation."""
        return CostCategory.LLM_GENERATION

    @property
    def input_schema(self) -> type[OllamaRequest]:
        """The request model."""
        return OllamaRequest

    @property
    def output_schema(self) -> type[OllamaResponse]:
        """The response model."""
        return OllamaResponse

    @property
    def cost_guard(self) -> CostGuard:
        """The guard consulted by :meth:`invoke` on every call."""
        return self._cost_guard

    # -- cost ----------------------------------------------------------------

    def cost_estimate(self, payload: OllamaRequest) -> Decimal:
        """Always zero: local CPU inference has no billing model to price."""
        return Decimal("0")

    # cost_actual: inherited default (reuses cost_estimate, i.e. zero) is
    # correct — there is no usage-based rate this could ever resolve to.

    # -- invocation ----------------------------------------------------------

    async def invoke(self, payload: OllamaRequest) -> OllamaResponse:
        """Generate text for one request via the local Ollama server.

        Budget enforcement is applied automatically by
        :meth:`marketingos.tools.base.Tool.__init_subclass__` — trivially,
        since the estimate is always zero, but every call still produces a
        ledger entry.

        Args:
            payload: The request to send.

        Returns:
            The generated text with Ollama's reported token counts.

        Raises:
            ToolExecutionError: If the server can't be reached (not
                running, wrong ``OLLAMA_BASE_URL``), the model isn't pulled,
                or the response is not shaped as expected.
        """
        body: dict[str, Any] = {
            "model": self._model,
            "system": payload.system_prompt,
            "prompt": payload.user_prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": payload.temperature,
                "num_predict": payload.max_output_tokens,
            },
        }
        url = f"{self._base_url}/api/generate"
        try:
            response = await self._client.post(url, json=body)
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as exc:
            raise ToolExecutionError(
                f"Could not reach Ollama at {self._base_url!r}. Is the server "
                f"running? Try `ollama serve`, or set {OLLAMA_BASE_URL_ENV} if "
                "it listens elsewhere."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ToolExecutionError(
                f"Ollama returned {exc.response.status_code} for model "
                f"{self._model!r}: {exc.response.text[:500]}. If the model "
                f"isn't pulled yet, run `ollama pull {self._model}`."
            ) from exc
        except httpx.TimeoutException as exc:
            # ReadTimeout stringifies to "", so never interpolate the exception
            # here — report the timeout and the generation length that caused it.
            raise ToolExecutionError(
                f"Ollama request to model {self._model!r} timed out after "
                f"{self._timeout_seconds:.0f}s (num_predict="
                f"{payload.max_output_tokens}). CPU inference of this model is "
                "too slow for that generation length on this hardware — lower "
                "models.max_tokens, use a smaller model, or raise "
                "timeout_seconds."
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolExecutionError(
                f"Ollama request failed for model {self._model!r}: {exc}"
            ) from exc

        result = self._parse(data)
        self._logger.bind(
            event="ollama.generated",
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            output_length=len(result.text),
        ).debug("Generated text")
        return result

    def _parse(self, data: dict[str, Any]) -> OllamaResponse:
        """Extract text and usage from a ``/api/generate`` response.

        Raises:
            ToolExecutionError: If no ``response`` text field is present.
        """
        text = data.get("response")
        if not text:
            raise ToolExecutionError(
                f"Ollama returned no completion text: {str(data)[:500]}"
            )
        return OllamaResponse(
            text=text,
            model=data.get("model") or self._model,
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )

    # -- LanguageModelPort adapter -------------------------------------------

    async def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        """Return the model's completion, satisfying ``LanguageModelPort``.

        Delegates to :meth:`invoke`, so the agent path is budget-enforced
        (trivially) exactly like the tool path.

        Args:
            system_prompt: The system prompt.
            user_prompt: The user prompt.

        Returns:
            The generated text.

        Raises:
            ToolExecutionError: If the request fails.
        """
        result = await self.invoke(
            OllamaRequest(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_output_tokens=self._default_max_output_tokens,
            )
        )
        return result.text

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()
