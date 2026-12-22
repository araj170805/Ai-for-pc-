"""Multimodal intelligence schemas, intent versioning, and Gemini client boundary."""

from app.intelligence.commands import CommandBatch, ComputerCommand
from app.intelligence.gemini import (
    GeminiClient,
    GeminiErrorCategory,
    GeminiInferenceBlockedError,
    GeminiResponse,
    classify_gemini_error,
    prepare_image_for_api,
)
from app.intelligence.intent import IntentManager

__all__ = [
    "CommandBatch",
    "ComputerCommand",
    "GeminiClient",
    "GeminiErrorCategory",
    "GeminiInferenceBlockedError",
    "GeminiResponse",
    "IntentManager",
    "classify_gemini_error",
    "prepare_image_for_api",
]
