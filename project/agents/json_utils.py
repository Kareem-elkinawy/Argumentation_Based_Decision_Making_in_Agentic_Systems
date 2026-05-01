"""Shared JSON parsing utilities for LLM outputs.

Small LLMs (e.g. llama-3.1-8b-instant) frequently emit:
  - ```json fenced blocks
  - // line comments inside JSON
  - /* block comments */
  - trailing commas
  - leading/trailing prose around the JSON
This module strips those defects before json.loads(), so the parsing layer
is robust to common LLM mistakes without changing the prompt.
"""
import json
import re


_LINE_COMMENT_RE = re.compile(r"//[^\n\r]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` fences, keeping the inner content."""
    text = text.strip()
    if "```" not in text:
        return text
    # Take content between the first pair of ``` fences if present
    parts = text.split("```")
    # parts[0] = before first fence, parts[1] = inside, parts[2:] = after
    if len(parts) >= 2:
        inner = parts[1]
        # Strip optional language tag like 'json'
        if inner.startswith("json"):
            inner = inner[4:]
        elif inner.startswith("JSON"):
            inner = inner[4:]
        return inner.strip()
    return text


def _slice_to_outer_brackets(text: str, opener: str, closer: str) -> str:
    """Return substring from first `opener` to last matching `closer`. Returns '' if not found."""
    start = text.find(opener)
    end = text.rfind(closer)
    if start == -1 or end == -1 or end < start:
        return ""
    return text[start:end + 1]


def _remove_comments_and_trailing_commas(text: str) -> str:
    """Strip // line comments, /* block */ comments, and trailing commas."""
    text = _BLOCK_COMMENT_RE.sub("", text)
    text = _LINE_COMMENT_RE.sub("", text)
    text = _TRAILING_COMMA_RE.sub(r"\1", text)
    return text


def parse_json_array(raw: str) -> list:
    """Parse an LLM response expected to be a JSON array.
    Returns [] on any parse failure.
    """
    if not raw:
        return []
    text = _strip_code_fences(raw)
    text = _slice_to_outer_brackets(text, "[", "]")
    if not text:
        return []
    text = _remove_comments_and_trailing_commas(text)
    try:
        result = json.loads(text)
        return result if isinstance(result, list) else []
    except json.JSONDecodeError:
        return []


def parse_json_object(raw: str) -> dict:
    """Parse an LLM response expected to be a JSON object.
    Returns {} on any parse failure.
    """
    if not raw:
        return {}
    text = _strip_code_fences(raw)
    text = _slice_to_outer_brackets(text, "{", "}")
    if not text:
        return {}
    text = _remove_comments_and_trailing_commas(text)
    try:
        result = json.loads(text)
        return result if isinstance(result, dict) else {}
    except json.JSONDecodeError:
        return {}
