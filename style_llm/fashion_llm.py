"""Vertex AI Gemini fashion attribute tagger, triggered Top-20 outfit reranker, and 1-line reasoner.

Follows production RecSys placement:
  - Offline: batch attribute tagging (seasonality, silhouette, TPO) feeding LightGBM features.
  - Online (triggered only): PDP/Agent Top-20 outfit reranking with thinking minimized/disabled.
  - Online (async): 1-line recommendation reasons for already-finalized Top-10 slates.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from google import genai
from google.genai import types

# Vertex AI Global published pricing (USD per 1M tokens)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),  # 2026 intro; 2027 standard is (1.50, 7.50)
}
MODEL_PRICING_2027_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (1.50, 7.50),
}


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"ranked_ids": [str(x) for x in parsed], "reasons": {}}
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    m_arr = re.search(r"\[.*\]", text, re.DOTALL)
    if m_arr:
        try:
            arr = json.loads(m_arr.group(0))
            if isinstance(arr, list):
                return {"ranked_ids": [str(x) for x in arr], "reasons": {}}
        except json.JSONDecodeError:
            pass
    # Fallback: extract quoted ASIN-like tokens if response was truncated
    ids = re.findall(r'"([A-Z0-9]{8,14})"', text)
    return {"ranked_ids": ids, "reasons": {}}


def _usage_and_cost(resp: Any, model_id: str) -> dict[str, Any]:
    um = getattr(resp, "usage_metadata", None)
    in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
    thought_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
    bill_out = out_tok + thought_tok
    p_in, p_out = MODEL_PRICING_PER_1M.get(model_id, (0.30, 2.50))
    p27_in, p27_out = MODEL_PRICING_2027_PER_1M.get(model_id, (0.30, 2.50))
    cost_2026 = (in_tok * p_in + bill_out * p_out) / 1_000_000.0
    cost_2027 = (in_tok * p27_in + bill_out * p27_out) / 1_000_000.0
    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thought_tokens": thought_tok,
        "cost_2026_usd": cost_2026,
        "cost_2027_usd": cost_2027,
    }


_CLIENT_CACHE: dict[tuple[str, str], genai.Client] = {}


def _get_client(project_id: str, location: str) -> genai.Client:
    key = (project_id, location)
    if key not in _CLIENT_CACHE:
        _CLIENT_CACHE[key] = genai.Client(vertexai=True, project=project_id, location=location)
    return _CLIENT_CACHE[key]


def _generate_with_retry(
    client: genai.Client,
    *,
    model_id: str,
    contents: str,
    config: types.GenerateContentConfig,
    max_attempts: int = 3,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(model=model_id, contents=contents, config=config)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < max_attempts:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _build_gen_config(model_id: str, max_output_tokens: int = 512) -> types.GenerateContentConfig:
    kwargs: dict[str, Any] = {
        "max_output_tokens": max_output_tokens,
        "response_mime_type": "application/json",
    }
    if "3.8-flash" in model_id or "3.5-flash" in model_id:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kwargs)


def rerank_candidates_with_gemini(
    *,
    project_id: str,
    location: str,
    model_id: str,
    user_profile_summary: str,
    month: int,
    seoul_temp_c: float,
    candidates: list[dict[str, Any]],
    top_k: int = 10,
) -> dict[str, Any]:
    """Rerank a candidate list using Vertex AI Gemini with thinking disabled for low latency."""
    client = _get_client(project_id, location)
    cand_lines = [
        f"- id={c['item_id']} | brand={c['brand']} | price=${c['price_usd']:.0f} | "
        f"season={c['garment_season']} | title={c['title'][:90]}"
        for c in candidates
    ]
    prompt = (
        "You are a fashion outfit reranker for a Korean clothing e-commerce platform.\n"
        f"Current month: {month} (Seoul avg temperature: {seoul_temp_c:.1f}C).\n"
        f"User history summary: {user_profile_summary}\n"
        "Candidates:\n"
        + "\n".join(cand_lines)
        + f"\nReturn strict JSON with keys:\n"
        f'  "ranked_ids": list of top {top_k} item_id strings ordered best-first matching user style, brand taste, and current Seoul season,\n'
        f'  "reasons": object mapping the top 3 item_ids to a concise 1-sentence Korean reason (<= 45 chars, no markdown).'
    )

    t0 = time.perf_counter()
    resp = _generate_with_retry(
        client,
        model_id=model_id,
        contents=prompt,
        config=_build_gen_config(model_id, max_output_tokens=600),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    usage = _usage_and_cost(resp, model_id)
    parsed = _extract_json_obj(resp.text or "{}")
    valid_ids = {c["item_id"] for c in candidates}
    ranked_ids = [str(i) for i in (parsed.get("ranked_ids") or []) if str(i) in valid_ids]
    # Backfill if LLM returned fewer than top_k valid IDs
    for c in candidates:
        if len(ranked_ids) >= top_k:
            break
        if c["item_id"] not in ranked_ids:
            ranked_ids.append(c["item_id"])
    return {
        "model_id": model_id,
        "ranked_ids": ranked_ids[:top_k],
        "reasons": parsed.get("reasons") or {},
        "latency_ms": latency_ms,
        **usage,
    }


def extract_offline_fashion_tags_with_gemini(
    *,
    project_id: str,
    location: str,
    model_id: str,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Batch-extract structured style/TPO/temperature-band tags for Cold-Start items offline."""
    client = _get_client(project_id, location)
    lines = [
        f"- id={it['item_id']} | brand={it['brand']} | cat={it['category']} | title={it['title'][:100]}"
        for it in items
    ]
    prompt = (
        "Extract structured fashion recommendation tags for each clothing item below.\n"
        "Items:\n"
        + "\n".join(lines)
        + '\nReturn strict JSON: {"items": {"<item_id>": {"style_tags": [2-3 lowercase tokens], '
        '"tpo_tags": [1-2 lowercase tokens], "temp_min_c": int, "temp_max_c": int}}}'
    )
    t0 = time.perf_counter()
    resp = _generate_with_retry(
        client,
        model_id=model_id,
        contents=prompt,
        config=_build_gen_config(model_id, max_output_tokens=2048),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    usage = _usage_and_cost(resp, model_id)
    parsed = _extract_json_obj(resp.text or "{}")
    tags_map = parsed.get("items")
    if not isinstance(tags_map, dict):
        tags_map = {k: v for k, v in parsed.items() if isinstance(v, dict)}
    return {
        "model_id": model_id,
        "tags_by_item": tags_map,
        "latency_ms": latency_ms,
        **usage,
    }
