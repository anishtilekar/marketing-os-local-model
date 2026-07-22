"""Tests for the local stable-diffusion.cpp image client.

Uses an injected fake subprocess runner and file reader (never a real binary,
model file, or LoRA on disk), the same testability pattern the module
docstring describes.
"""

from __future__ import annotations

import io
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image

from marketingos.exceptions.tool import ToolConfigurationError, ToolExecutionError
from marketingos.models.cost import CostLedger
from marketingos.services.cost_guard import CostGuard
from marketingos.tools.image.stable_diffusion_cpp_client import (
    StableDiffusionCppClient,
    SubprocessResult,
)


def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    image = Image.new("RGB", (width, height), (10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _guard() -> CostGuard:
    return CostGuard(CostLedger(max_budget=Decimal("100")), run_id=uuid4())


class FakeRunner:
    """Records the argv it was called with and returns a canned result."""

    def __init__(self, *, returncode: int = 0, stderr: str = "") -> None:
        self.argv: list[str] = []
        self.calls = 0
        self._returncode = returncode
        self._stderr = stderr

    async def __call__(self, argv: list[str]) -> SubprocessResult:
        self.calls += 1
        self.argv = argv
        return SubprocessResult(returncode=self._returncode, stdout="", stderr=self._stderr)


def _fake_file_reader(_path: Path) -> bytes:
    return _png_bytes()


def _make_client(
    runner: FakeRunner, *, tmp_path: Path, lora_dir: str | None = "/loras"
) -> StableDiffusionCppClient:
    return StableDiffusionCppClient(
        cost_guard=_guard(),
        model_path="/models/sd1.5-q4.gguf",
        lora_dir=lora_dir,
        output_dir=tmp_path,
        subprocess_runner=runner,
        file_reader=_fake_file_reader,
    )


def test_missing_model_path_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SD_CPP_MODEL_PATH", raising=False)
    with pytest.raises(ToolConfigurationError):
        StableDiffusionCppClient(cost_guard=_guard())


async def test_generate_returns_exact_dimensions(tmp_path: Path) -> None:
    runner = FakeRunner()
    client = _make_client(runner, tmp_path=tmp_path)

    ref = await client.generate(
        prompt="a cat on a skateboard",
        negative_prompt="dogs",
        width=1080,
        height=1350,
    )

    assert ref.width == 1080
    assert ref.height == 1350
    assert ref.media_type == "image/png"
    assert Path(ref.uri).exists()
    assert runner.calls == 1


async def test_lcm_settings_applied_when_lora_configured(tmp_path: Path) -> None:
    runner = FakeRunner()
    client = _make_client(runner, tmp_path=tmp_path, lora_dir="/loras")

    await client.generate(prompt="a cat", negative_prompt="", width=512, height=512)

    argv = runner.argv
    assert "--lora-model-dir" in argv
    assert argv[argv.index("--lora-model-dir") + 1] == "/loras"
    assert argv[argv.index("--steps") + 1] == "4"
    assert argv[argv.index("--cfg-scale") + 1] == "1.0"
    assert argv[argv.index("--sampling-method") + 1] == "lcm"
    # The LoRA tag is folded into the prompt text.
    prompt_arg = argv[argv.index("-p") + 1]
    assert "<lora:lcm-lora-sd15:1.0>" in prompt_arg


async def test_plain_sd15_settings_when_no_lora(tmp_path: Path) -> None:
    runner = FakeRunner()
    client = _make_client(runner, tmp_path=tmp_path, lora_dir=None)

    await client.generate(prompt="a cat", negative_prompt="", width=512, height=512)

    argv = runner.argv
    assert "--lora-model-dir" not in argv
    assert argv[argv.index("--steps") + 1] == "20"
    assert argv[argv.index("--sampling-method") + 1] == "euler_a"
    prompt_arg = argv[argv.index("-p") + 1]
    assert "<lora:" not in prompt_arg


async def test_negative_prompt_passed_as_native_flag(tmp_path: Path) -> None:
    runner = FakeRunner()
    client = _make_client(runner, tmp_path=tmp_path)

    await client.generate(
        prompt="a cat", negative_prompt="blurry, low quality", width=512, height=512
    )

    argv = runner.argv
    assert "-n" in argv
    assert argv[argv.index("-n") + 1] == "blurry, low quality"


async def test_nonzero_exit_raises_with_stderr(tmp_path: Path) -> None:
    runner = FakeRunner(returncode=1, stderr="error: failed to load model")
    client = _make_client(runner, tmp_path=tmp_path)

    with pytest.raises(ToolExecutionError, match="failed to load model"):
        await client.generate(prompt="a cat", negative_prompt="", width=512, height=512)


async def test_cost_is_always_zero(tmp_path: Path) -> None:
    """Local CPU inference has no billing model — cost is never priced."""
    runner = FakeRunner()
    client = _make_client(runner, tmp_path=tmp_path)

    ledger = client.cost_guard.ledger
    await client.generate(prompt="a cat", negative_prompt="", width=512, height=512)

    assert len(ledger.entries) == 1
    assert ledger.entries[0].actual_cost == Decimal("0")


async def test_missing_binary_raises_actionable_message(tmp_path: Path) -> None:
    async def _raise_oserror(argv: list[str]) -> SubprocessResult:
        raise FileNotFoundError("no such file")

    client = StableDiffusionCppClient(
        cost_guard=_guard(),
        model_path="/models/sd1.5-q4.gguf",
        output_dir=tmp_path,
        subprocess_runner=_raise_oserror,
        file_reader=_fake_file_reader,
    )

    with pytest.raises(ToolExecutionError, match="SD_CPP_BINARY_PATH"):
        await client.generate(prompt="a cat", negative_prompt="", width=512, height=512)
