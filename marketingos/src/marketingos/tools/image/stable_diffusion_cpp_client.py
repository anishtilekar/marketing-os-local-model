"""Stable Diffusion 1.5 + LCM-LoRA image generation via stable-diffusion.cpp.

Shells out to a local ``stable-diffusion.cpp`` binary
(https://github.com/leejet/stable-diffusion.cpp) running a *quantized*
Stable Diffusion 1.5 checkpoint (GGUF) accelerated with an LCM LoRA, as a
:class:`~marketingos.tools.base.Tool` registered under the
``image_generation`` capability, satisfying
:class:`marketingos.agents.designer.ImageGenerationPort`.

Why this combination
--------------------
SD1.5 (quantized) + LCM-LoRA on ``stable-diffusion.cpp`` is the most
realistic way to get usable image-generation speed and acceptable quality
on 16 GB RAM with no discrete GPU: the quantized checkpoint keeps the
resident memory small enough for a CPU box, and the LCM LoRA collapses
generation to ~4 sampling steps instead of SD1.5's usual ~20-30 — the
difference between a render taking seconds instead of minutes on CPU.

Setup (one-time, on the machine that runs the backend)
--------------------------------------------------------
1. Build or download the ``stable-diffusion.cpp`` CLI binary and put it on
   ``PATH`` as ``sd`` (or point ``SD_CPP_BINARY_PATH`` at it).
2. Download a quantized SD1.5 checkpoint in GGUF format (e.g. a Q4_0/Q8_0
   conversion of ``runwayml/stable-diffusion-v1-5``) and set
   ``SD_CPP_MODEL_PATH`` to its file path.
3. Download an LCM LoRA for SD1.5 (e.g. a ``stable-diffusion.cpp``-
   compatible conversion of ``latent-consistency/lcm-lora-sdv1-5``) into a
   directory and set ``SD_CPP_LORA_DIR`` to that directory. Its filename
   stem (without extension) is the LoRA name this client references in the
   prompt (default: ``lcm-lora-sd15``; override via ``lora_name=`` if your
   file is named differently).
4. Set ``image_provider: sd_cpp`` in ``config/models.yaml`` (already the
   default on the ``local-model`` branch).

If ``SD_CPP_LORA_DIR``/``lora_name`` is left unset, this client still runs
plain quantized SD1.5 without LCM acceleration — correct output, just far
more sampling steps and much slower on CPU. See :data:`_DEFAULT_STEPS`.

No API key, no network egress, no per-image billing: like
:class:`~marketingos.tools.llm.ollama_client.OllamaClient`, cost is
unconditionally zero.

Local LoRA convention
----------------------
``stable-diffusion.cpp`` activates a LoRA via a ``<lora:name:weight>`` tag
embedded directly in the prompt text, combined with ``--lora-model-dir``
telling it which directory to search for ``<name>.safetensors``. This
client appends that tag automatically when a LoRA is configured, so
callers pass a plain prompt exactly as they would to any other image
client.

Same call shape as the other image clients
---------------------------------------------
:meth:`generate` satisfies ``ImageGenerationPort`` exactly like
``GeminiImageClient``/``FluxSchnellClient`` — output is piped through the
same :class:`~marketingos.tools.image.compositor.Compositor` so the
caller's exact ``width``/``height`` are guaranteed regardless of what the
CLI actually rendered. Switching to/from this provider is a
:mod:`marketingos.tools.factory` config edit, never an agent code change.

Testability
-----------
The subprocess call and the resulting file read are both injectable
(``subprocess_runner``, ``file_reader``), so unit tests can verify argv
construction and error handling without a real binary, model file, or
LoRA on disk.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Final
from uuid import uuid4

from loguru import logger

from marketingos.agents.designer import GeneratedImageRef
from marketingos.exceptions.tool import ToolConfigurationError, ToolExecutionError
from marketingos.models.cost import CostCategory
from marketingos.services.cost_guard import CostGuard
from marketingos.tools.base import Tool
from marketingos.tools.image.compositor import Compositor, ImageMediaType
from marketingos.tools.image.image_gen_client import ImageGenerationRequest

__all__ = [
    "IMAGE_GENERATION",
    "SD_CPP_BINARY_PATH_ENV",
    "SD_CPP_LORA_DIR_ENV",
    "SD_CPP_MODEL_PATH_ENV",
    "SubprocessResult",
    "StableDiffusionCppClient",
]

#: Capability key under which this tool registers.
IMAGE_GENERATION: Final[str] = "image_generation"

#: Environment variables pointing at machine-local install/model paths —
#: these vary per machine (like an API key would), so they belong in the
#: environment, not in the shared ``models.yaml``.
SD_CPP_BINARY_PATH_ENV: Final[str] = "SD_CPP_BINARY_PATH"
SD_CPP_MODEL_PATH_ENV: Final[str] = "SD_CPP_MODEL_PATH"
SD_CPP_LORA_DIR_ENV: Final[str] = "SD_CPP_LORA_DIR"

_DEFAULT_BINARY: Final[str] = "sd"

#: Filename stem (no extension) of the LCM LoRA this client looks for by
#: default inside ``SD_CPP_LORA_DIR`` — matches the common naming used when
#: converting ``latent-consistency/lcm-lora-sdv1-5`` for stable-diffusion.cpp.
_DEFAULT_LORA_NAME: Final[str] = "lcm-lora-sd15"

#: LCM collapses SD1.5's usual ~20-30 steps down to ~4 — the entire point of
#: pairing it with the LoRA on CPU-only hardware.
_LCM_STEPS: Final[int] = 4
_LCM_CFG_SCALE: Final[float] = 1.0
_LCM_SAMPLING_METHOD: Final[str] = "lcm"

#: Without the LCM LoRA, plain quantized SD1.5 needs its usual step count
#: and classifier-free guidance scale to render correctly.
_DEFAULT_STEPS: Final[int] = 20
_DEFAULT_CFG_SCALE: Final[float] = 7.0
_DEFAULT_SAMPLING_METHOD: Final[str] = "euler_a"

_DEFAULT_OUTPUT_DIR: Final[Path] = Path("data/cache/generated_images")

_EXTENSION_BY_MEDIA_TYPE: Final[dict[ImageMediaType, str]] = {
    ImageMediaType.PNG: ".png",
    ImageMediaType.JPEG: ".jpg",
    ImageMediaType.WEBP: ".webp",
}


@dataclass(frozen=True, slots=True)
class SubprocessResult:
    """Outcome of running the ``stable-diffusion.cpp`` CLI once."""

    returncode: int
    stdout: str
    stderr: str


SubprocessRunner = Callable[[list[str]], Awaitable[SubprocessResult]]
FileReader = Callable[[Path], bytes]


async def _run_subprocess(argv: list[str]) -> SubprocessResult:
    """Default runner: execute ``argv`` as a real child process."""
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    return SubprocessResult(
        returncode=process.returncode if process.returncode is not None else -1,
        stdout=stdout.decode("utf-8", errors="replace"),
        stderr=stderr.decode("utf-8", errors="replace"),
    )


class StableDiffusionCppClient(Tool[ImageGenerationRequest, GeneratedImageRef]):
    """Image generation via a local ``stable-diffusion.cpp`` process.

    Unconditionally free, like ``OllamaClient`` — there is no billing model
    for local CPU compute to ever switch on. Still participates in the cost
    guard and ledger (see ``Tool.__init_subclass__``), so every call still
    produces a ``Decimal("0")`` entry.
    """

    def __init__(
        self,
        *,
        cost_guard: CostGuard,
        binary_path: str | None = None,
        model_path: str | None = None,
        lora_dir: str | None = None,
        lora_name: str = _DEFAULT_LORA_NAME,
        lora_weight: float = 1.0,
        output_dir: Path = _DEFAULT_OUTPUT_DIR,
        compositor: Compositor | None = None,
        subprocess_runner: SubprocessRunner | None = None,
        file_reader: FileReader | None = None,
        timeout_seconds: float = 600.0,
    ) -> None:
        """Initialise the client.

        Args:
            cost_guard: Guard enforcing the run's budget. Required: see
                ``Tool.cost_guard``.
            binary_path: Path to (or name on ``PATH`` of) the
                ``stable-diffusion.cpp`` CLI binary. Defaults to the
                ``SD_CPP_BINARY_PATH`` environment variable, then ``"sd"``.
            model_path: Path to the quantized SD1.5 GGUF checkpoint.
                Defaults to the ``SD_CPP_MODEL_PATH`` environment variable.
            lora_dir: Directory containing the LCM LoRA weights. Defaults
                to the ``SD_CPP_LORA_DIR`` environment variable. If neither
                is set, generation runs without LCM acceleration (see
                module docstring).
            lora_name: Filename stem (no extension) of the LoRA inside
                ``lora_dir`` to reference via the ``<lora:name:weight>``
                prompt tag. Only applied when a LoRA directory is
                configured.
            lora_weight: LoRA strength passed in the prompt tag.
            output_dir: Local directory generated images are written to
                after normalization. Same default as the other image
                clients, so downstream stages resolve assets with no extra
                wiring.
            compositor: Post-processor normalizing output to the exact
                requested dimensions/format. Defaults to a fresh
                ``Compositor``.
            subprocess_runner: Executes the CLI invocation. Defaults to a
                real child process; tests inject a fake to avoid touching
                the filesystem or requiring the binary/model to exist.
            file_reader: Reads the CLI's output file into bytes. Defaults
                to ``Path.read_bytes``; tests inject a fake alongside a
                fake ``subprocess_runner``.
            timeout_seconds: Wall-clock timeout for one generation. CPU
                inference is far slower than a hosted API even with LCM.

        Raises:
            ToolConfigurationError: If no model path is configured.
        """
        resolved_binary = (
            binary_path
            if binary_path is not None
            else os.environ.get(SD_CPP_BINARY_PATH_ENV, _DEFAULT_BINARY)
        )
        resolved_model_path = (
            model_path
            if model_path is not None
            else os.environ.get(SD_CPP_MODEL_PATH_ENV)
        )
        if not resolved_model_path:
            raise ToolConfigurationError(
                "No stable-diffusion.cpp model path: pass model_path= or set "
                f"{SD_CPP_MODEL_PATH_ENV} to a quantized SD1.5 GGUF checkpoint "
                "(see module docstring for where to get one)."
            )
        resolved_lora_dir = (
            lora_dir if lora_dir is not None else os.environ.get(SD_CPP_LORA_DIR_ENV)
        )

        self._binary = resolved_binary
        self._model_path = resolved_model_path
        self._lora_dir = resolved_lora_dir
        self._lora_name = lora_name
        self._lora_weight = lora_weight
        self._output_dir = output_dir
        self._compositor = compositor or Compositor()
        self._cost_guard = cost_guard
        self._runner = subprocess_runner or _run_subprocess
        self._file_reader = file_reader or Path.read_bytes
        self._timeout_seconds = timeout_seconds
        self._logger = logger.bind(
            component="StableDiffusionCppClient",
            lcm_enabled=self._lcm_enabled,
        )

    @property
    def _lcm_enabled(self) -> bool:
        """Whether an LCM LoRA directory is configured."""
        return self._lora_dir is not None

    # -- Tool identity -------------------------------------------------------

    @property
    def name(self) -> str:
        """The model file's basename, recorded as ``CostEntry.tool_name``."""
        return Path(self._model_path).name

    @property
    def capability(self) -> str:
        """This tool provides ``image_generation``."""
        return IMAGE_GENERATION

    @property
    def provider(self) -> str:
        """Recorded as ``CostEntry.provider``."""
        return "stable-diffusion.cpp"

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
        """Always zero: local CPU inference has no billing model to price."""
        return Decimal("0")

    # cost_actual: inherited default (reuses cost_estimate, i.e. zero) is
    # correct — there is no usage-based rate this could ever resolve to.

    # -- invocation ----------------------------------------------------------

    async def invoke(self, payload: ImageGenerationRequest) -> GeneratedImageRef:
        """Render one image via the CLI, normalize it, and persist it locally.

        Budget enforcement is applied automatically by
        :meth:`marketingos.tools.base.Tool.__init_subclass__` — trivially,
        since the estimate is always zero, but every call still produces a
        ledger entry.

        Args:
            payload: The request to render.

        Returns:
            The normalized asset's reference, at exactly the requested
            dimensions and format.

        Raises:
            ToolExecutionError: If the CLI process fails (missing binary,
                missing/corrupt model, unwritable output path), times out,
                or its output file can't be read, decoded, or re-encoded.
        """
        asset_id = f"img_{uuid4().hex}"
        raw_output_path = self._output_dir / f"{asset_id}_raw.png"
        argv = self._build_argv(payload, output_path=raw_output_path)

        try:
            result = await asyncio.wait_for(
                self._runner(argv), timeout=self._timeout_seconds
            )
        except TimeoutError as exc:
            raise ToolExecutionError(
                f"stable-diffusion.cpp did not finish within "
                f"{self._timeout_seconds:.0f}s. CPU generation is slow — "
                "consider raising timeout_seconds, reducing image size, or "
                "confirming the LCM LoRA is configured (see module docstring)."
            ) from exc
        except OSError as exc:
            raise ToolExecutionError(
                f"Could not run stable-diffusion.cpp binary {self._binary!r}: "
                f"{exc}. Is it built/installed and on PATH, or is "
                f"{SD_CPP_BINARY_PATH_ENV} set correctly?"
            ) from exc

        if result.returncode != 0:
            raise ToolExecutionError(
                f"stable-diffusion.cpp exited with code {result.returncode}: "
                f"{result.stderr[:500] or result.stdout[:500]}"
            )

        try:
            raw_bytes = await asyncio.to_thread(self._file_reader, raw_output_path)
        except OSError as exc:
            raise ToolExecutionError(
                f"stable-diffusion.cpp reported success but its output file "
                f"{raw_output_path} could not be read: {exc}"
            ) from exc

        normalized = await asyncio.to_thread(
            self._compositor.normalize,
            raw_bytes,
            width=payload.width,
            height=payload.height,
            media_type=payload.media_type,
        )
        path = await self._persist(asset_id, normalized, media_type=payload.media_type)

        self._logger.bind(
            event="sd_cpp.generated",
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

    def _build_argv(
        self, payload: ImageGenerationRequest, *, output_path: Path
    ) -> list[str]:
        """Compose the CLI invocation for one generation.

        LCM settings (4 steps, cfg-scale 1.0, ``lcm`` sampler) are used only
        when a LoRA directory is configured; otherwise this falls back to
        plain quantized SD1.5's usual settings (see module-level constants).
        """
        lcm = self._lcm_enabled
        steps = _LCM_STEPS if lcm else _DEFAULT_STEPS
        cfg_scale = _LCM_CFG_SCALE if lcm else _DEFAULT_CFG_SCALE
        sampling_method = _LCM_SAMPLING_METHOD if lcm else _DEFAULT_SAMPLING_METHOD

        argv = [
            self._binary,
            "-m",
            self._model_path,
            "-p",
            self._compose_prompt(payload.prompt),
            "-o",
            str(output_path),
            "-W",
            str(payload.width),
            "-H",
            str(payload.height),
            "--steps",
            str(steps),
            "--cfg-scale",
            str(cfg_scale),
            "--sampling-method",
            sampling_method,
        ]
        if payload.negative_prompt.strip():
            argv.extend(["-n", payload.negative_prompt])
        if lcm:
            assert self._lora_dir is not None  # narrowed by _lcm_enabled
            argv.extend(["--lora-model-dir", self._lora_dir])
        return argv

    def _compose_prompt(self, prompt: str) -> str:
        """Append the ``<lora:name:weight>`` tag when LCM is configured."""
        if not self._lcm_enabled:
            return prompt
        return f"{prompt} <lora:{self._lora_name}:{self._lora_weight}>"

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

    # -- ImageGenerationPort adapter -------------------------------------------

    async def generate(
        self, *, prompt: str, negative_prompt: str, width: int, height: int
    ) -> GeneratedImageRef:
        """Render one image, satisfying ``ImageGenerationPort``.

        Delegates to :meth:`invoke`, so the agent path is budget-enforced
        exactly like the tool path.

        Args:
            prompt: The generation prompt.
            negative_prompt: Content to steer away from — unlike Gemini/FLUX,
                stable-diffusion.cpp has a native ``-n`` negative-prompt
                flag, so this is a hard constraint, not folded into the
                prompt text.
            width: Exact target width in pixels.
            height: Exact target height in pixels.

        Returns:
            The normalized asset's reference.

        Raises:
            ToolExecutionError: If the CLI process fails.
        """
        return await self.invoke(
            ImageGenerationRequest(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
            )
        )
