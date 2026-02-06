"""
InsightStream — Intelligence Hub.
Takes Smart Summary + User Persona and returns strictly formatted JSON for the dashboard.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

# Optional: use OpenAI if OPENAI_API_KEY is set
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


SCHEMA = {
    "dashboard_title": "string",
    "summary_metric_cards": [
        {"label": "str", "column": "str", "op": "sum|avg|count"}
    ],
    "charts": [
        {
            "type": "bar|line|scatter|pie",
            "x": "column",
            "y": "column",
            "title": "str",
            "description": "why this matters"
        }
    ],
    "suggested_questions": ["string"]
}


def _get_client() -> Any:
    if OpenAI is None:
        return None
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    return OpenAI(api_key=key)


def _build_prompt(smart_summary_text: str, role: str, goal: str) -> str:
    return f"""You are a business intelligence expert. Given schema and sample data (NOT the full dataset), design a dashboard for the viewer.

## Viewer context
- Role: {role}
- Critical question to answer: {goal}

## Data summary (schema and samples only — no full data)
{smart_summary_text}

Return a single JSON object (no markdown, no code fence) with this exact structure. Use only column names that appear in the schema. Prefer sum/avg/count for metrics and bar/line/scatter/pie for charts.

{json.dumps(SCHEMA, indent=2)}

Output only the JSON object, nothing else."""


def _extract_json(text: str) -> dict[str, Any]:
    """Extract JSON from model output, tolerating markdown code blocks."""
    text = text.strip()
    # Remove optional markdown code block
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            text = match.group(1).strip()
    return json.loads(text)


def _validate_and_coerce(response: dict[str, Any]) -> dict[str, Any]:
    """Ensure required keys and types for the dashboard."""
    out = {
        "dashboard_title": response.get("dashboard_title") or "InsightStream Dashboard",
        "summary_metric_cards": response.get("summary_metric_cards") or [],
        "charts": response.get("charts") or [],
        "suggested_questions": response.get("suggested_questions") or [],
    }
    if not isinstance(out["summary_metric_cards"], list):
        out["summary_metric_cards"] = []
    if not isinstance(out["charts"], list):
        out["charts"] = []
    if not isinstance(out["suggested_questions"], list):
        out["suggested_questions"] = []
    return out


def generate_dashboard_spec(smart_summary_text: str, role: str, goal: str) -> dict[str, Any]:
    """
    Call LLM with Smart Summary + Persona; return parsed and validated JSON spec.
    If no API key or LLM unavailable, returns a minimal default spec.
    """
    client = _get_client()
    if client is None:
        return _default_spec(smart_summary_text)

    prompt = _build_prompt(smart_summary_text, role, goal)
    try:
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": "You output only valid JSON. No explanation, no markdown."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        text = resp.choices[0].message.content or "{}"
        raw = _extract_json(text)
        return _validate_and_coerce(raw)
    except Exception:
        return _default_spec(smart_summary_text)


def _default_spec(smart_summary_text: str) -> dict[str, Any]:
    """Fallback when LLM is unavailable: use first columns for a minimal spec."""
    # Parse column names from summary text if possible
    cols = []
    if "Columns:" in smart_summary_text:
        part = smart_summary_text.split("Columns:")[1].split("\n")[0].strip()
        cols = [c.strip() for c in part.split(",")][:4]
    if not cols:
        cols = ["column_1", "column_2"]

    return {
        "dashboard_title": "InsightStream Dashboard",
        "summary_metric_cards": [
            {"label": "Total count", "column": cols[0] if cols else "id", "op": "count"}
        ],
        "charts": [
            {
                "type": "bar",
                "x": cols[0],
                "y": cols[1] if len(cols) > 1 else cols[0],
                "title": "Overview",
                "description": "Default chart when AI is unavailable.",
            }
        ],
        "suggested_questions": ["Filter by date?", "Compare segments?", "What drives the metric?"],
    }
