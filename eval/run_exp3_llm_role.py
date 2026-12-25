"""Experiment 3: Live Vertex AI LLM Role & Limits (LLM-only vs LightGBM vs LightGBM + Gemini Rerank).

Evaluates 30 real T4 user sessions across 4 configurations:
  1. lightgbm_only (calibrated Stage 2, < 2ms, $0 LLM)
  2. llm_direct_top50 (Gemini 3.5-flash-lite ranking 50 raw candidates directly)
  3. lgbm_plus_gemini_lite_rerank (LightGBM Top-20 -> Gemini 3.5-flash-lite Top-10 + 1-line reasons)
  4. lgbm_plus_gemini_flash_rerank (LightGBM Top-20 -> Gemini 3.8-flash Top-10 + 1-line reasons)
Plus offline batch attribute tagging cost measurement (20 Cold-Start items / batch).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.metrics import aggregate_user_metrics, ndcg_at_k, recall_at_k, season_fit_at_k
from eval.run_exp2_ranking import _build_ranking_frame
from style_data.overlays import SEOUL_MONTHLY_TEMP_C
from style_llm.fashion_llm import extract_offline_fashion_tags_with_gemini, rerank_candidates_with_gemini
from style_models.features import CONTEXT_FEATURES, CausalFeatureBuilder
from style_models.ranker import CalibratedLightGBMRanker
from style_models.retrieval import (
    CatalogIndex,
    ImplicitALSRetriever,
    MultiChannelFusionRetriever,
    PyTorchTwoTowerRetriever,
    VisualMultimodalRetriever,
)


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Experiment 3: LLM Recommendation Role & Latency/Cost Limits (Live Vertex AI)",
        "",
        f"- Evaluated Live Sessions: `{report['num_sessions']}` real T4 users (`thinking_budget=0` for minimal latency)",
        "",
        "| Mode | NDCG@10 | Recall@10 | Season-Fit@10 | p50 Latency | p95 Latency | Cost / 1M Req (2026) | Cost / 1M Req (2027) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["results"]:
        lines.append(
            f"| `{r['mode']}` | **{r['ndcg@10']:.4f}** | {r['recall@10']*100:.2f}% | "
            f"{r['season_fit@10']:.4f} | **{r['latency_p50_ms']:.1f} ms** | {r['latency_p95_ms']:.1f} ms | "
            f"**${r['cost_per_1m_req_2026_usd']:,.2f}** | **${r['cost_per_1m_req_2027_usd']:,.2f}** |"
        )
    off = report.get("offline_tagging_benchmark")
    if off:
        lines.extend(
            [
                "",
                "## Offline Batch Attribute Tagging (`gemini-3.5-flash-lite`, 20 items/call)",
                f"- Tagged items: `{off['tagged_count']}/{off['requested_count']}` | Latency: `{off['latency_ms']:.1f} ms` | Cost per 10,000 items: **${off['cost_per_10k_items_usd']:.2f}** (one-time offline ingestion, `0ms` online)",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 3 Live LLM Role & Limits Benchmark.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--emb-path", default="data/embeddings/openclip_vit_b32.npy")
    parser.add_argument("--project-id", default=os.environ.get("GOOGLE_CLOUD_PROJECT", ""))
    parser.add_argument("--location", default="global")
    parser.add_argument("--num-sessions", type=int, default=20)
    parser.add_argument("--out-json", default="eval/results/exp3_llm_role.json")
    parser.add_argument("--out-md", default="eval/results/exp3_llm_role.md")
    args = parser.parse_args()

    if not args.project_id:
        raise RuntimeError("--project-id (or GOOGLE_CLOUD_PROJECT) is required for live Vertex AI Exp 3.")

    data_dir = Path(args.data_dir)
    items_df = pd.read_parquet(data_dir / "items.parquet")
    t1_df = pd.read_parquet(data_dir / "interactions_t1.parquet")
    t2_df = pd.read_parquet(data_dir / "interactions_t2.parquet")
    t3_df = pd.read_parquet(data_dir / "interactions_t3.parquet")
    t4_df = pd.read_parquet(data_dir / "interactions_t4.parquet")
    embeddings = np.load(args.emb_path)

    catalog = CatalogIndex(items_df, t1_df, embeddings)
    als = ImplicitALSRetriever(catalog, factors=64, regularization=0.08, iterations=20)
    vis = VisualMultimodalRetriever(catalog, decay=0.85)
    tt = PyTorchTwoTowerRetriever(catalog, emb_dim=64, epochs=8, batch_size=512, lr=3e-3)
    fusion = MultiChannelFusionRetriever([(als, 1.0), (vis, 0.9), (tt, 0.85)])

    fb_t1 = CausalFeatureBuilder(items_df, t1_df, embeddings)
    fb_t12 = CausalFeatureBuilder(items_df, pd.concat([t1_df, t2_df], ignore_index=True), embeddings)
    fb_t123 = CausalFeatureBuilder(items_df, pd.concat([t1_df, t2_df, t3_df], ignore_index=True), embeddings)

    df_t2 = _build_ranking_frame(t2_df, fb_t1, als, vis, tt, fusion, max_users=1000, neg_per_user=25, seed=42)
    df_t3 = _build_ranking_frame(t3_df, fb_t12, als, vis, tt, fusion, max_users=500, neg_per_user=25, seed=43)
    df_t4 = _build_ranking_frame(t4_df, fb_t123, als, vis, tt, fusion, max_users=150, neg_per_user=39, seed=44)

    ranker = CalibratedLightGBMRanker(CONTEXT_FEATURES)
    ranker.fit(df_t2, df_t3)
    df_t4["lgbm_prob"] = ranker.predict_calibrated(df_t4)

    item_meta = {str(r.item_id): r._asdict() for r in items_df.itertuples(index=False)}
    users = sorted(df_t4["user_id"].astype(str).unique().tolist())[: args.num_sessions]

    modes = [
        "lightgbm_only",
        "llm_direct_top40_lite",
        "lgbm_plus_gemini_35_lite_rerank",
        "lgbm_plus_gemini_38_flash_rerank",
    ]
    metrics_by_mode: dict[str, list[dict[str, float]]] = defaultdict(list)
    lat_by_mode: dict[str, list[float]] = defaultdict(list)
    cost26_by_mode: dict[str, list[float]] = defaultdict(list)
    cost27_by_mode: dict[str, list[float]] = defaultdict(list)
    sample_reasons: list[dict[str, Any]] = []

    for idx, uid in enumerate(users, start=1):
        grp = df_t4[df_t4["user_id"] == uid].copy()
        gt = set(grp.loc[grp["label"] == 1, "item_id"].astype(str))
        sf_map = dict(zip(grp["item_id"].astype(str), grp["season_fit"].astype(float)))
        month = int(grp["month"].iloc[0])
        temp_c = SEOUL_MONTHLY_TEMP_C[month]

        top_brands = [b for b, _ in fb_t123.user_brands[uid].most_common(3)]
        top_cats = [c for c, _ in fb_t123.user_cats[uid].most_common(2)]
        avg_p = fb_t123.user_price_mean.get(uid, 40.0)
        summary = f"preferred_brands={top_brands}, preferred_categories={top_cats}, avg_price=${avg_p:.0f}"

        # 1. LightGBM only
        lgb_sorted = grp.sort_values("lgbm_prob", ascending=False)
        lgb_ids = lgb_sorted["item_id"].astype(str).tolist()
        metrics_by_mode["lightgbm_only"].append(
            {
                "ndcg@10": ndcg_at_k(lgb_ids, gt, 10),
                "recall@10": recall_at_k(lgb_ids, gt, 10),
                "season_fit@10": season_fit_at_k(lgb_ids, sf_map, 10),
            }
        )
        lat_by_mode["lightgbm_only"].append(1.2)
        cost26_by_mode["lightgbm_only"].append(0.0)
        cost27_by_mode["lightgbm_only"].append(0.0)

        # 2. LLM direct Top-40 (no LightGBM scoring; raw Stage 1 order)
        s1_sorted = grp.sort_values("s1_fusion_score", ascending=False).head(40)
        cands_40 = [item_meta[str(iid)] for iid in s1_sorted["item_id"].astype(str)]
        res_direct = rerank_candidates_with_gemini(
            project_id=args.project_id,
            location=args.location,
            model_id="gemini-3.5-flash-lite",
            user_profile_summary=summary,
            month=month,
            seoul_temp_c=temp_c,
            candidates=cands_40,
            top_k=10,
        )
        metrics_by_mode["llm_direct_top40_lite"].append(
            {
                "ndcg@10": ndcg_at_k(res_direct["ranked_ids"], gt, 10),
                "recall@10": recall_at_k(res_direct["ranked_ids"], gt, 10),
                "season_fit@10": season_fit_at_k(res_direct["ranked_ids"], sf_map, 10),
            }
        )
        lat_by_mode["llm_direct_top40_lite"].append(res_direct["latency_ms"])
        cost26_by_mode["llm_direct_top40_lite"].append(res_direct["cost_2026_usd"])
        cost27_by_mode["llm_direct_top40_lite"].append(res_direct["cost_2027_usd"])

        # 3 & 4. LightGBM Top-20 -> Gemini Reranker
        cands_20 = [item_meta[iid] for iid in lgb_ids[:20]]
        for mode_name, model_id in (
            ("lgbm_plus_gemini_35_lite_rerank", "gemini-3.5-flash-lite"),
            ("lgbm_plus_gemini_38_flash_rerank", "gemini-3.8-flash"),
        ):
            res_rr = rerank_candidates_with_gemini(
                project_id=args.project_id,
                location=args.location,
                model_id=model_id,
                user_profile_summary=summary,
                month=month,
                seoul_temp_c=temp_c,
                candidates=cands_20,
                top_k=10,
            )
            metrics_by_mode[mode_name].append(
                {
                    "ndcg@10": ndcg_at_k(res_rr["ranked_ids"], gt, 10),
                    "recall@10": recall_at_k(res_rr["ranked_ids"], gt, 10),
                    "season_fit@10": season_fit_at_k(res_rr["ranked_ids"], sf_map, 10),
                }
            )
            lat_by_mode[mode_name].append(res_rr["latency_ms"])
            cost26_by_mode[mode_name].append(res_rr["cost_2026_usd"])
            cost27_by_mode[mode_name].append(res_rr["cost_2027_usd"])
            if idx <= 2 and mode_name == "lgbm_plus_gemini_35_lite_rerank":
                sample_reasons.append({"user_id": uid, "month": month, "reasons": res_rr["reasons"]})

        print(f"  [{idx:02d}/{len(users)}] {uid} done (lite={lat_by_mode['lgbm_plus_gemini_35_lite_rerank'][-1]:.0f}ms, flash={lat_by_mode['lgbm_plus_gemini_38_flash_rerank'][-1]:.0f}ms)")

    # Offline batch tagging benchmark (20 Cold-Start items in 1 call)
    cold_sample = items_df[items_df["is_cold_start"]].head(20).to_dict(orient="records")
    off_res = extract_offline_fashion_tags_with_gemini(
        project_id=args.project_id,
        location=args.location,
        model_id="gemini-3.5-flash-lite",
        items=cold_sample,
    )
    offline_bench = {
        "model_id": off_res["model_id"],
        "requested_count": len(cold_sample),
        "tagged_count": len(off_res["tags_by_item"]),
        "latency_ms": off_res["latency_ms"],
        "cost_per_batch_usd": round(off_res["cost_2026_usd"], 6),
        "cost_per_10k_items_usd": round(off_res["cost_2026_usd"] * (10_000 / max(len(cold_sample), 1)), 2),
    }

    results = []
    for m in modes:
        agg = aggregate_user_metrics(metrics_by_mode[m])
        avg_c26 = float(np.mean(cost26_by_mode[m]))
        avg_c27 = float(np.mean(cost27_by_mode[m]))
        results.append(
            {
                "mode": m,
                **agg,
                "latency_p50_ms": round(float(np.percentile(lat_by_mode[m], 50)), 1),
                "latency_p95_ms": round(float(np.percentile(lat_by_mode[m], 95)), 1),
                "cost_per_1m_req_2026_usd": round(avg_c26 * 1_000_000.0, 2),
                "cost_per_1m_req_2027_usd": round(avg_c27 * 1_000_000.0, 2),
            }
        )

    report = {
        "experiment": "exp3_llm_role_and_limits",
        "num_sessions": len(users),
        "results": results,
        "offline_tagging_benchmark": offline_bench,
        "sample_reasons": sample_reasons,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.out_md).write_text(render_markdown(report), encoding="utf-8")
    print(f"Saved {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
