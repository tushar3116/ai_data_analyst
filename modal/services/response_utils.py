"""Shared response normalization utilities for LangChain and Gemini outputs."""

from __future__ import annotations

import ast
import json
import re
from typing import Any


_NON_TEXT_BLOCK_TYPES = {"thinking", "reasoning", "tool_use", "tool_call", "function_call"}


def _try_parse_serialized_blocks(text: str) -> Any | None:
    """Detect if a string is a serialized Python/JSON list of Gemini content blocks."""
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    if "'type'" not in stripped and '"type"' not in stripped:
        return None

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(stripped)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
    return None


def _extract_from_dict(item: dict[str, Any]) -> list[str]:
    """Extract readable text parts from a dictionary block or message payload."""
    block_type = str(item.get("type", "")).lower().strip()
    if block_type in _NON_TEXT_BLOCK_TYPES:
        return []

    if block_type == "text" and "text" in item:
        return [extract_text_from_response(item["text"])]

    for key in ("text", "output_text", "answer", "output", "content", "message", "value"):
        if key in item and item[key] is not None:
            extracted = extract_text_from_response(item[key])
            if extracted:
                return [extracted]

    # Tool / execution result fallback
    if "result" in item and item["result"] is not None:
        extracted = extract_text_from_response(item["result"])
        if extracted:
            return [extracted]

    return []


def extract_text_from_response(response: Any) -> str:
    """Normalize plain strings, AIMessage objects, Gemini content blocks, lists, and dicts into clean text.

    Never exposes raw Python reprs such as `[{'type': 'text', 'text': '...'}]` when
    text content can be extracted.
    """
    if response is None:
        return ""

    if isinstance(response, str):
        # Guard against an already-stringified list of Gemini content blocks
        parsed_blocks = _try_parse_serialized_blocks(response)
        if parsed_blocks is not None:
            extracted = extract_text_from_response(parsed_blocks)
            if extracted:
                return extracted
        return response.strip()

    if isinstance(response, (int, float, bool)):
        return str(response)

    # LangChain BaseMessage / AIMessage / ToolMessage or similar objects
    if hasattr(response, "content"):
        content = getattr(response, "content")
        extracted = extract_text_from_response(content)
        if extracted:
            return extracted

    if hasattr(response, "text") and not isinstance(response, type):
        text_attr = getattr(response, "text")
        if isinstance(text_attr, str) and text_attr.strip():
            return text_attr.strip()

    if isinstance(response, dict):
        parts = [part for part in _extract_from_dict(response) if part]
        return "\n\n".join(parts).strip()

    if isinstance(response, (list, tuple)):
        parts: list[str] = []
        for item in response:
            text_part = extract_text_from_response(item)
            if text_part:
                parts.append(text_part)
        # Join adjacent text blocks cleanly without duplicating whitespace
        joined = "\n\n".join(parts).strip()
        return re.sub(r"\n{3,}", "\n\n", joined)

    # Generic fallback for other objects (avoid raw object memory addresses)
    return str(response).strip()
