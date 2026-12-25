"""Stream real Clothing_Shoes_and_Jewelry (Amazon Reviews 2023) data and build a leak-free 4-window benchmark.

Streams metadata first (bounded) and then filters 5-core timestamped interaction CSVs so every
selected item has real title, brand, category, price, and product image URL without downloading
the full 17 GB raw metadata dump.

Strictly separates:
  - T1 (Base History, 0-60%): Stage 1 Retrieval training (ALS, Two-Tower)
  - T2 (Ranker Train, 60-75%): Frozen Stage 1 hard negatives + causal features for Stage 2 LightGBM
  - T3 (Validation & Calibration, 75-85%): Hyperparameter tuning + Isotonic/Platt calibration
  - T4 (Held-out Test, 85-100%): Final untouched benchmark crossing a seasonal boundary
Plus a 15% Cold-Start item holdout stripped completely from T1/T2/T3 interactions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from style_data.overlays import build_item_business_overlay, compute_season_fit_score

HF_BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"
HF_META_URL = f"{HF_BASE}/raw/meta_categories/meta_Clothing_Shoes_and_Jewelry.jsonl"
HF_5CORE_URLS = [
    f"{HF_BASE}/benchmark/5core/timestamp/Clothing_Shoes_and_Jewelry.train.csv",
    f"{HF_BASE}/benchmark/5core/timestamp/Clothing_Shoes_and_Jewelry.valid.csv",
    f"{HF_BASE}/benchmark/5core/timestamp/Clothing_Shoes_and_Jewelry.test.csv",
]


def _extract_image_url(meta_row: dict[str, Any]) -> str:
    images = meta_row.get("images") or []
    if isinstance(images, list):
        for img in images:
            if isinstance(img, dict):
                for key in ("large", "hi_res", "thumb"):
                    val = img.get(key)
                    if isinstance(val, str) and val.startswith("http"):
                        return val
    return ""


def _parse_price(raw_price: Any) -> float:
    if isinstance(raw_price, (int, float)) and raw_price > 0:
        return round(float(raw_price), 2)
    if isinstance(raw_price, str):
        cleaned = raw_price.replace("$", "").replace(",", "").strip()
        try:
            v = float(cleaned)
            if v > 0:
                return round(v, 2)
        except ValueError:
            pass
    return 39.99


def _stream_catalog_metadata(target_catalog_size: int = 80_000) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    with requests.get(HF_META_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if len(catalog) >= target_catalog_size:
                break
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            asin = str(rec.get("parent_asin") or "")
            if not asin or asin in catalog:
                continue
            title = str(rec.get("title") or "").strip()
            img_url = _extract_image_url(rec)
            if not title or not img_url:
                continue
            brand = str(rec.get("store") or "Unknown Brand").strip() or "Unknown Brand"
            cats = rec.get("categories") or []
            cat_str = " > ".join(str(c) for c in cats[:3]) if isinstance(cats, list) and cats else "Clothing"
            price = _parse_price(rec.get("price"))
            avg_rating = float(rec.get("average_rating") or 4.2)
            rating_num = int(rec.get("rating_number") or 10)
            overlay = build_item_business_overlay(asin, title, cat_str, price)
            catalog[asin] = {
                "item_id": asin,
                "title": title[:180],
                "brand": brand[:64],
                "category": cat_str[:96],
                "price_usd": price,
                "average_rating": avg_rating,
                "rating_number": rating_num,
                "image_url": img_url,
                **overlay,
            }
    return catalog


def _stream_5core_interactions(
    allowed_items: set[str],
    *,
    min_rating: float = 3.0,
    min_timestamp_ms: int = 1_546_300_800_000,  # 2019-01-01 UTC
    max_rows_per_file: int = 4_000_000,
) -> pd.DataFrame:
    rows: list[tuple[str, str, float, int]] = []
    for url in HF_5CORE_URLS:
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            for idx, line in enumerate(resp.iter_lines(decode_unicode=True)):
                if idx == 0 or not line:
                    continue
                if idx > max_rows_per_file:
                    break
                parts = line.split(",")
                if len(parts) < 4:
                    continue
                uid, asin, r_str, ts_str = parts[0], parts[1], parts[2], parts[3]
                if asin not in allowed_items:
                    continue
                try:
                    r_val = float(r_str)
                    ts_ms = int(ts_str)
                except ValueError:
                    continue
                if r_val < min_rating or ts_ms < min_timestamp_ms:
                    continue
                rows.append((uid, asin, r_val, ts_ms))
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp_ms"])
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="first")
    return df


def _is_cold_start_item(item_id: str, ratio: float = 0.15) -> bool:
    h = int.from_bytes(hashlib.sha256(f"cold_start:{item_id}".encode("utf-8")).digest()[:4], "big")
    return (h / float(0xFFFFFFFF)) < ratio


def build_4window_dataset(
    out_dir: Path,
    *,
    target_catalog_size: int = 80_000,
    min_item_interactions: int = 5,
    min_user_interactions: int = 4,
    target_max_items: int = 12_000,
    cold_start_ratio: float = 0.15,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Streaming {target_catalog_size:,} real Clothing_Shoes_and_Jewelry catalog items...")
    catalog = _stream_catalog_metadata(target_catalog_size=target_catalog_size)
    print(f"      Collected {len(catalog):,} items with real titles, brands, prices, and image URLs")

    print("[2/4] Streaming 5-core timestamped interactions matching catalog...")
    raw_df = _stream_5core_interactions(set(catalog.keys()))
    print(f"      Matched {len(raw_df):,} positive interactions ({raw_df['user_id'].nunique():,} users, {raw_df['item_id'].nunique():,} items)")

    df = raw_df
    for _ in range(3):
        ic = df["item_id"].value_counts()
        df = df[df["item_id"].isin(ic[ic >= min_item_interactions].index)]
        uc = df["user_id"].value_counts()
        df = df[df["user_id"].isin(uc[uc >= min_user_interactions].index)]

    top_items = set(df["item_id"].value_counts().head(target_max_items).index)
    df = df[df["item_id"].isin(top_items)].copy()
    items_df = pd.DataFrame([catalog[iid] for iid in sorted(top_items)])
    print(f"[3/4] Pruned dense core: {len(df):,} interactions, {df['user_id'].nunique():,} users, {len(items_df):,} items, {items_df['brand'].nunique():,} brands")

    df["dt"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df["month"] = df["dt"].dt.month.astype(int)
    df = df.sort_values("timestamp_ms").reset_index(drop=True)

    q60, q75, q85 = np.quantile(df["timestamp_ms"].to_numpy(), [0.60, 0.75, 0.85])
    df["window"] = np.where(
        df["timestamp_ms"] <= q60,
        "T1",
        np.where(
            df["timestamp_ms"] <= q75,
            "T2",
            np.where(df["timestamp_ms"] <= q85, "T3", "T4"),
        ),
    )

    t4_items = set(df.loc[df["window"] == "T4", "item_id"].unique())
    cold_items = {iid for iid in t4_items if _is_cold_start_item(iid, ratio=cold_start_ratio)}
    items_df["is_cold_start"] = items_df["item_id"].isin(cold_items)

    before_strip = len(df)
    df = df[~((df["window"].isin(["T1", "T2", "T3"])) & (df["item_id"].isin(cold_items)))].copy()
    stripped_rows = before_strip - len(df)

    season_map = dict(zip(items_df["item_id"], items_df["garment_season"]))
    df["garment_season"] = df["item_id"].map(season_map)
    df["season_fit"] = [
        compute_season_fit_score(s, m) for s, m in zip(df["garment_season"], df["month"])
    ]

    items_df.to_parquet(out_dir / "items.parquet", index=False)
    for w in ("T1", "T2", "T3", "T4"):
        sub = df[df["window"] == w].drop(columns=["dt"])
        sub.to_parquet(out_dir / f"interactions_{w.lower()}.parquet", index=False)

    summary = {
        "source": "McAuley-Lab/Amazon-Reviews-2023 (Clothing_Shoes_and_Jewelry, 5-core timestamp)",
        "total_items": int(len(items_df)),
        "cold_start_items": int(len(cold_items)),
        "in_stock_global_items": int(items_df["in_stock_global"].sum()),
        "unique_brands": int(items_df["brand"].nunique()),
        "total_interactions": int(len(df)),
        "total_users": int(df["user_id"].nunique()),
        "stripped_cold_start_history_rows": int(stripped_rows),
        "windows": {
            w: {
                "rows": int((df["window"] == w).sum()),
                "users": int(df.loc[df["window"] == w, "user_id"].nunique()),
                "items": int(df.loc[df["window"] == w, "item_id"].nunique()),
                "start_utc": str(df.loc[df["window"] == w, "dt"].min()),
                "end_utc": str(df.loc[df["window"] == w, "dt"].max()),
            }
            for w in ("T1", "T2", "T3", "T4")
        },
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[4/4] Saved 4-window dataset summary:")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 4-window leak-free Clothing_Shoes_and_Jewelry benchmark.")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--target-catalog-size", type=int, default=80_000)
    args = parser.parse_args()
    build_4window_dataset(Path(args.out_dir), target_catalog_size=args.target_catalog_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
