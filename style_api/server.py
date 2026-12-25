"""Production Cloud Run entrypoint for GougleStyle Fashion RecSys API with optional Memorystore Redis state."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI

from style_api.app import FeedbackRequest, RecommendRequest, SimilarImageRequest, StyleRecService
from style_data.multimodal import deterministic_mock_embeddings
from style_data.overlays import build_item_business_overlay
from style_models.features import CONTEXT_FEATURES


def _build_serving_catalog(n_items: int = 240, n_users: int = 80) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(2026)
    brands = [
        "Musinsa Standard",
        "Mardi Mercredi",
        "Matin Kim",
        "Covernat",
        "Thisisneverthat",
        "Andersson Bell",
        "Atelier Nain",
        "emis",
        "Ader Error",
        "Gentle Studio",
    ]
    templates = [
        ("Winter Heavy Goose Down Puffer", "Outerwear"),
        ("Merino Wool Crewneck Knit", "Tops"),
        ("Spring Oversized Trench Coat", "Outerwear"),
        ("Summer Linen Short Sleeve Shirt", "Tops"),
        ("Selvedge Straight Denim Jeans", "Bottoms"),
        ("Cashmere Blend Tailored Blazer", "Jackets"),
    ]
    items: list[dict[str, Any]] = []
    for i in range(n_items):
        iid = f"STYLE-{i:04d}"
        title_base, cat = templates[i % len(templates)]
        brand = brands[i % len(brands)]
        price = float(39 + (i % 8) * 18)
        ov = build_item_business_overlay(iid, f"{brand} {title_base}", cat, price)
        ov["in_stock_global"] = i >= 8
        items.append(
            {
                "item_id": iid,
                "title": f"{brand} {title_base} #{i % 12 + 1}",
                "brand": brand,
                "category": cat,
                "price_usd": price,
                "average_rating": round(4.1 + (i % 9) * 0.1, 1),
                "rating_number": 30 + i * 2,
                "image_url": "",
                "is_cold_start": i >= n_items - 30,
                **ov,
            }
        )
    items_df = pd.DataFrame(items)

    rows: list[dict[str, Any]] = []
    ts = 1_760_000_000_000
    for u in range(n_users):
        uid = f"CUST-{u + 1:04d}"
        pref = u % 6
        pool = [i for i in range(8, n_items - 30) if i % 6 in (pref, (pref + 1) % 6)]
        chosen = rng.choice(pool, size=min(10, len(pool)), replace=False)
        for j, idx in enumerate(chosen):
            rows.append(
                {
                    "user_id": uid,
                    "item_id": f"STYLE-{int(idx):04d}",
                    "rating": 5.0,
                    "timestamp_ms": ts + j * 86_400_000,
                    "month": 10,
                }
            )
    hist_df = pd.DataFrame(rows)
    embs = deterministic_mock_embeddings(items_df["item_id"].tolist(), dim=64)
    return items_df, hist_df, embs


def _connect_redis() -> tuple[Any | None, str]:
    host = os.environ.get("REDIS_HOST", "").strip()
    port = int(os.environ.get("REDIS_PORT", "6379"))
    if not host:
        return None, "disabled"
    try:
        import redis

        client = redis.Redis(host=host, port=port, socket_connect_timeout=2.0, socket_timeout=2.0, decode_responses=True)
        client.ping()
        return client, f"connected:{host}:{port}"
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"


def create_cloud_app() -> FastAPI:
    items_df, hist_df, embs = _build_serving_catalog()
    service = StyleRecService(items_df=items_df, history_df=hist_df, embeddings=embs, ranker=None)
    redis_client, redis_status = _connect_redis()

    app = FastAPI(
        title="GougleStyle Fashion RecSys API (Seoul Cloud Run + Memorystore Redis)",
        version="1.0.0",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        redis_live = False
        bandit_redis_updates = 0
        if redis_client is not None:
            try:
                redis_live = bool(redis_client.ping())
                raw_cnt = redis_client.get("gouglestyle:bandit:updates")
                bandit_redis_updates = int(raw_cnt) if raw_cnt else 0
            except Exception:
                redis_live = False
        return {
            "status": "ok",
            "service": "gougle-style",
            "region": os.environ.get("GCP_REGION", "asia-northeast3"),
            "catalog_items": len(service.catalog.item_ids),
            "in_stock_items": int(service.catalog.in_stock_mask.sum()),
            "features": len(CONTEXT_FEATURES),
            "redis_status": redis_status,
            "redis_live": redis_live,
            "redis_bandit_updates": bandit_redis_updates,
        }

    @app.post("/api/recommend")
    def recommend(req: RecommendRequest) -> dict[str, Any]:
        result = service.recommend(req)
        result["tb3_margin_stripped"] = True
        return result

    @app.post("/api/similar-image")
    def similar_image(req: SimilarImageRequest) -> dict[str, Any]:
        return service.similar_by_image(req)

    @app.post("/api/feedback")
    def feedback(req: FeedbackRequest) -> dict[str, Any]:
        result = service.record_feedback(req)
        if redis_client is not None:
            try:
                pipe = redis_client.pipeline()
                pipe.incr("gouglestyle:bandit:updates")
                for idx, val in enumerate(req.context_vector):
                    pipe.hincrbyfloat("gouglestyle:bandit:b", f"dim_{idx}", float(req.reward * val))
                pipe_res = pipe.execute()
                result["redis_persisted"] = True
                result["redis_total_updates"] = int(pipe_res[0])
            except Exception as exc:
                result["redis_persisted"] = False
                result["redis_error"] = type(exc).__name__
        else:
            result["redis_persisted"] = False
        return result

    return app


app = create_cloud_app()
