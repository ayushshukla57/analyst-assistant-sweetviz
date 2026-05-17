"""
LLM client using Google Gemini via the google-genai SDK (module name unchanged).

Uses the Gemini 1.5 Flash model. Set GEMINI_API_KEY in backend/.env.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from google import genai
from google.genai import types

MODEL = "gemini-1.5-flash"


def send_message(
    user_message: str,
    *,
    system: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.2,
) -> str:
    """
    Send a single user message (plus optional system prompt) and return assistant text.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)

    config_kwargs: dict[str, Any] = {
        "max_output_tokens": max_tokens,
        "temperature": temperature,
    }
    if system:
        config_kwargs["system_instruction"] = system

    response = client.models.generate_content(
        model=MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    return _extract_response_text(response)


def _extract_response_text(response: Any) -> str:
    """Normalize Gemini generate_content response to plain text."""
    try:
        t = getattr(response, "text", None)
        if t is not None and str(t).strip():
            return str(t)
    except (ValueError, AttributeError):
        pass

    parts: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", None) or []:
            ptext = getattr(part, "text", None)
            if ptext:
                parts.append(str(ptext))
    return "".join(parts)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from model output; tolerates fenced markdown."""
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def fetch_cleaning_plan_from_profile(profile_json: str) -> list[dict[str, Any]] | None:
    """
    Ask the model for structured cleaning steps. Returns None if the call or JSON is invalid.
    """
    prompt = (
        "You are a data cleaning expert. Analyze this dataset profile and return ONLY valid JSON "
        'with no explanation or markdown:\n'
        '{ "cleaning_steps": [ { "column", "issue", "action", "reason", "beginner_explanation" } ] }\n'
        f"Dataset profile: {profile_json}\n"
        "Respond ONLY with valid JSON. Do not include any explanation or markdown."
    )
    try:
        text = send_message(prompt, max_tokens=4096, temperature=0.1)
        data = extract_json_object(text)
        if not data:
            return None
        steps = data.get("cleaning_steps")
        if not isinstance(steps, list) or len(steps) == 0:
            return None
        return [s for s in steps if isinstance(s, dict)]
    except Exception:
        return None
