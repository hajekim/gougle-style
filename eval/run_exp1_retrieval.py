"""Experiment 1: Stage 1 Multi-Channel Retrieval Benchmark on Held-Out T4 + 15% Cold-Start Items.

Compares 5 retrievers trained strictly on T1 history (zero T2/T3/T4 leakage):
  1. Popularity
  2. Implicit ALS (Collaborative Filtering)
  3. Visual Multimodal ANN (OpenCLIP ViT-B-32 on real garment images + text)
  4. PyTorch Two-Tower (User Tower + Multimodal Item Tower, InfoNCE loss)
  5. Multi-Channel Fusion (Weighted RRF: ALS + Visual + Two-Tower)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.metrics import (
    aggregate_user_metrics,
    brand_diversity_metrics,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from style_data.multimodal import compute_openclip_embeddings, download_item_images
from style_models.retrieval import (
    BaseRetriever,
    CatalogIndex,
    ImplicitALSRetriever,
    MultiChannelFusionRetriever,
    PopularityRetriever,
    PyTorchTwoTowerRetriever,
    VisualMultimodalRetriever,
)


def evaluate_retriever(
    retriever: BaseRetriever,
    eval_users: list[str],
    user_gt_all: dict[str, set[str]],
    user_gt_cold: dict[str, set[str]],
    item_brand: dict[str, str],
) -> dict[str, Any]:
    rows_all: list[dict[str, float]] = []
    rows_cold: list[dict[str, float]] = []
    latencies_ms: list[float] = []

    for uid in eval_users:
        t0 = time.perf_counter()
        recs = retriever.recommend(uid, top_k=50, exclude_seen=True, apply_stock_filter=True)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        rec_ids = [iid for iid, _ in recs]

        gt_all = user_gt_all[uid]
        div = brand_diversity_metrics(rec_ids, item_brand, k=10)
        rows_all.append(
            {
                "recall@20": recall_at_k(rec_ids, gt_all, 20),
                "recall@50": recall_at_k(rec_ids, gt_all, 50),
                "ndcg@10": ndcg_at_k(rec_ids, gt_all, 10),
                "mrr@20": mrr_at_k(rec_ids, gt_all, 20),
                "unique_brands@10": div["unique_brands"],
                "max_brand_share@10": div["max_brand_share"],
            }
        )
        gt_cold = user_gt_cold.get(uid)
        if gt_cold:
            rows_cold.append(
                {
                    "cold_recall@20": recall_at_k(rec_ids, gt_cold, 20),
                    "cold_recall@50": recall_at_k(rec_ids, gt_cold, 50),
                    "cold_ndcg@10": ndcg_at_k(rec_ids, gt_cold, 10),
                }
            )

    agg = aggregate_user_metrics(rows_all)
    agg_cold = aggregate_user_metrics(rows_cold) if rows_cold else {
        "cold_recall@20": 0.0,
        "cold_recall@50": 0.0,
        "cold_ndcg@10": 0.0,
    }
    return {
        "name": retriever.name,
        "eval_users": len(eval_users),
        "cold_eval_users": len(rows_cold),
        **agg,
        **agg_cold,
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Experiment 1: Stage 1 Multi-Channel Retrieval Benchmark (Held-Out T4 + 15% Cold-Start)",
        "",
        f"- Catalog: `{report['catalog_items']:,}` items (`{report['cold_start_items']:,}` strict Cold-Start items, `{report['image_stats']['num_real_images_encoded']:,}` real garment images encoded via `{report['image_stats']['model']}` on `{report['image_stats']['device']}`)",
        f"- Evaluated T4 Users: `{report['eval_users']:,}` (Cold-Start subset: `{report['cold_eval_users']:,}` users)",
        "",
        "| Retriever | Recall@20 | Recall@50 | NDCG@10 | MRR@20 | Cold Recall@20 | Cold Recall@50 | Unique Brands@10 | p50 Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["results"]:
        lines.append(
            f"| `{r['name']}` | {r['recall@20']*100:.2f}% | {r['recall@50']*100:.2f}% | "
            f"{r['ndcg@10']:.4f} | {r['mrr@20']:.4f} | **{r['cold_recall@20']*100:.2f}%** | "
            f"**{r['cold_recall@50']*100:.2f}%** | {r['unique_brands@10']:.2f} | {r['latency_p50_ms']:.2f} ms |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 1 Stage 1 Retrieval Benchmark.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--emb-path", default="data/embeddings/openclip_vit_b32.npy")
    parser.add_argument("--max-eval-users", type=int, default=2000)
    parser.add_argument("--out-json", default="eval/results/exp1_retrieval.json")
    parser.add_argument("--out-md", default="eval/results/exp1_retrieval.md")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    items_df = pd.read_parquet(data_dir / "items.parquet")
    t1_df = pd.read_parquet(data_dir / "interactions_t1.parquet")
    t4_df = pd.read_parquet(data_dir / "interactions_t4.parquet")

    emb_path = Path(args.emb_path)
    img_dir = Path(args.image_dir)
    if emb_path.exists():
        embeddings = np.load(emb_path)
        image_stats = {
            "model": "openclip:ViT-B-32/laion2b_s34b_b79k",
            "device": "cached",
            "num_items": int(len(items_df)),
            "num_real_images_encoded": int(len(list(img_dir.glob("*.jpg")))),
        }
    else:
        print(f"[1/3] Downloading real garment thumbnails for {len(items_df):,} items...")
        image_paths = download_item_images(items_df, img_dir, max_workers=24)
        print(f"      Downloaded/cached {len(image_paths):,} real garment images")
        print("[2/3] Computing OpenCLIP ViT-B-32 multimodal embeddings...")
        embeddings, image_stats = compute_openclip_embeddings(items_df, image_paths, emb_path)
        print("      OpenCLIP stats:", json.dumps(image_stats))

    catalog = CatalogIndex(items_df, t1_df, embeddings)
    in_stock_set = set(items_df.loc[items_df["in_stock_global"], "item_id"].astype(str))
    cold_set = set(items_df.loc[items_df["is_cold_start"], "item_id"].astype(str))
    item_brand = dict(zip(items_df["item_id"].astype(str), items_df["brand"].astype(str)))

    # Build T4 ground truth strictly for users who have T1 history and in-stock T4 positives
    user_gt_all: dict[str, set[str]] = defaultdict(set)
    user_gt_cold: dict[str, set[str]] = defaultdict(set)
    for row in t4_df.itertuples(index=False):
        uid = str(row.user_id)
        iid = str(row.item_id)
        if uid in catalog.user_to_idx and iid in in_stock_set:
            user_gt_all[uid].add(iid)
            if iid in cold_set:
                user_gt_cold[uid].add(iid)

    all_eval_users = sorted(user_gt_all.keys())
    rng = np.random.default_rng(42)
    if len(all_eval_users) > args.max_eval_users:
        # Ensure strong Cold-Start representation while sampling deterministically
        cold_users = [u for u in all_eval_users if u in user_gt_cold]
        warm_only = [u for u in all_eval_users if u not in user_gt_cold]
        n_cold = min(len(cold_users), args.max_eval_users // 2)
        chosen_cold = list(rng.choice(cold_users, size=n_cold, replace=False))
        n_warm = min(len(warm_only), args.max_eval_users - len(chosen_cold))
        chosen_warm = list(rng.choice(warm_only, size=n_warm, replace=False))
        eval_users = sorted(chosen_cold + chosen_warm)
    else:
        eval_users = all_eval_users

    print(f"[3/3] Training Stage 1 retrievers on T1 ({len(t1_df):,} rows) and evaluating on {len(eval_users):,} T4 users...")
    pop = PopularityRetriever(catalog)
    als = ImplicitALSRetriever(catalog, factors=64, regularization=0.08, iterations=20)
    vis = VisualMultimodalRetriever(catalog, decay=0.85)
    tt = PyTorchTwoTowerRetriever(catalog, emb_dim=64, epochs=8, batch_size=512, lr=3e-3)
    fusion = MultiChannelFusionRetriever(
        [(pop, 1.0), (als, 0.9), (vis, 0.95), (tt, 0.7)], rrf_k=60, per_channel_k=250
    )

    results = []
    for ret in (pop, als, vis, tt, fusion):
        res = evaluate_retriever(ret, eval_users, user_gt_all, user_gt_cold, item_brand)
        results.append(res)
        print(
            f"  {res['name']:22s} | R@20={res['recall@20']*100:5.2f}% | R@50={res['recall@50']*100:5.2f}% | "
            f"NDCG@10={res['ndcg@10']:.4f} | ColdR@20={res['cold_recall@20']*100:5.2f}% | p50={res['latency_p50_ms']:.2f}ms"
        )

    report = {
        "experiment": "exp1_stage1_retrieval",
        "catalog_items": int(len(items_df)),
        "cold_start_items": int(len(cold_set)),
        "eval_users": len(eval_users),
        "cold_eval_users": int(sum(1 for u in eval_users if u in user_gt_cold)),
        "image_stats": image_stats,
        "results": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(render_markdown(report), encoding="utf-8")
    print(f"Saved {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
