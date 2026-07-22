"""Language-model tools MarketingOS agents call for text generation."""

from __future__ import annotations

from .gemini_client import (
    DEFAULT_MODEL,
    GEMINI_API_KEY_ENV,
    TEXT_GENERATION,
    GeminiClient,
    GeminiRequest,
    GeminiResponse,
)
from .ollama_client import (
    DEFAULT_MODEL as OLLAMA_DEFAULT_MODEL,
)
from .ollama_client import (
    OLLAMA_BASE_URL_ENV,
    OllamaClient,
    OllamaRequest,
    OllamaResponse,
)

__all__ = [
    "DEFAULT_MODEL",
    "GEMINI_API_KEY_ENV",
    "GeminiClient",
    "GeminiRequest",
    "GeminiResponse",
    "OLLAMA_BASE_URL_ENV",
    "OLLAMA_DEFAULT_MODEL",
    "OllamaClient",
    "OllamaRequest",
    "OllamaResponse",
    "TEXT_GENERATION",
]
