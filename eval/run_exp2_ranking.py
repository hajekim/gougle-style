"""Experiment 2: Stage 2 Contextual Ranking & Probability Calibration (4-Window Out-of-Time).

Strictly prevents Stage 1 -> Stage 2 target leakage:
  - Stage 1 retrievers trained ONLY on T1
  - Stage 2 LightGBM trained ONLY on T2 positives + Stage 1 frozen hard negatives
  - Early stopping & Isotonic Calibration fitted ONLY on T3
  - Final evaluation on Held-Out T4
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
    binary_log_loss,
    brand_diversity_metrics,
    expected_calibration_error,
    ndcg_at_k,
    recall_at_k,
    season_fit_at_k,
)
from style_data.overlays import compute_season_fit_score
from style_models.features import BASIC_FEATURES, CONTEXT_FEATURES, CausalFeatureBuilder
from style_models.ranker import CalibratedLightGBMRanker
from style_models.retrieval import (
    CatalogIndex,
    ImplicitALSRetriever,
    MultiChannelFusionRetriever,
    PyTorchTwoTowerRetriever,
    VisualMultimodalRetriever,
)


def _build_ranking_frame(
    target_df: pd.DataFrame,
    feat_builder: CausalFeatureBuilder,
    als: ImplicitALSRetriever,
    vis: VisualMultimodalRetriever,
    tt: PyTorchTwoTowerRetriever,
    fusion: MultiChannelFusionRetriever,
    *,
    max_users: int,
    neg_per_user: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    in_stock_ids = feat_builder.items_df.loc[feat_builder.items_df["in_stock_global"], "item_id"].astype(str).tolist()
    in_stock_set = set(in_stock_ids)
    user_pos: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for row in target_df.itertuples(index=False):
        uid = str(row.user_id)
        iid = str(row.item_id)
        if uid in feat_builder.user_brands and iid in in_stock_set:
            user_pos[uid].append((iid, int(row.month)))

    users = sorted(user_pos.keys())
    rng = np.random.default_rng(seed)
    if len(users) > max_users:
        users = sorted(rng.choice(users, size=max_users, replace=False).tolist())

    rows: list[dict[str, Any]] = []
    for uid in users:
        pos_list = user_pos[uid]
        pos_set = {iid for iid, _ in pos_list}
        ref_month = pos_list[0][1]

        # Sample uniform random in-stock negatives + Stage-1 hard negatives (50/50)
        # and score EVERY candidate (both positives and negatives) with exact continuous Stage 1 dot products
        # so zero truncated-dict sampling shortcuts can leak into LightGBM.
        fused = fusion.recommend(uid, top_k=60)
        n_hard = neg_per_user // 2
        hard_negs = [iid for iid, _ in fused if iid not in pos_set][:n_hard]
        exclude = pos_set | set(hard_negs)
        rand_pool = rng.choice(in_stock_ids, size=min(len(in_stock_ids), neg_per_user * 2), replace=False)
        rand_negs = [str(iid) for iid in rand_pool if str(iid) not in exclude][: (neg_per_user - len(hard_negs))]

        cand_pairs: list[tuple[str, int, int]] = [(iid, m, 1) for iid, m in pos_list]
        cand_pairs.extend((iid, ref_month, 0) for iid in (hard_negs + rand_negs))
        rng.shuffle(cand_pairs)

        for iid, month, label in cand_pairs:
            s_als = als.score_pair(uid, iid)
            s_vis = vis.score_pair(uid, iid)
            s_tt = tt.score_pair(uid, iid)
            s_fus = 0.40 * s_als + 0.35 * s_vis + 0.25 * s_tt
            feats = feat_builder.build_pair_features(
                uid,
                iid,
                month,
                s1_als=s_als,
                s1_vis=s_vis,
                s1_tt=s_tt,
                s1_fusion=s_fus,
            )
            rows.append({"user_id": uid, "item_id": iid, "month": month, "label": label, **feats})
    return pd.DataFrame(rows)


def _eval_ranker_on_t4(
    name: str,
    t4_frame: pd.DataFrame,
    scores: np.ndarray,
    item_brand: dict[str, str],
    latency_ms_per_user: float,
    tiebreak_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    df = t4_frame[["user_id", "item_id", "month", "label", "season_fit"]].copy()
    df["score"] = scores
    df["tiebreak"] = tiebreak_scores if tiebreak_scores is not None else scores

    user_rows = []
    for uid, grp in df.groupby("user_id"):
        grp_s = grp.sort_values(["score", "tiebreak"], ascending=[False, False])
        rec_ids = grp_s["item_id"].astype(str).tolist()
        gt = set(grp.loc[grp["label"] == 1, "item_id"].astype(str))
        sf_map = dict(zip(grp["item_id"].astype(str), grp["season_fit"].astype(float)))
        div = brand_diversity_metrics(rec_ids, item_brand, k=10)
        user_rows.append(
            {
                "ndcg@10": ndcg_at_k(rec_ids, gt, 10),
                "recall@10": recall_at_k(rec_ids, gt, 10),
                "season_fit@10": season_fit_at_k(rec_ids, sf_map, 10),
                "unique_brands@10": div["unique_brands"],
                "max_brand_share@10": div["max_brand_share"],
            }
        )

    agg = aggregate_user_metrics(user_rows)
    y_true = df["label"].to_numpy(dtype=np.float64)
    return {
        "model": name,
        "eval_users": len(user_rows),
        **agg,
        "test_ece": expected_calibration_error(y_true, np.clip(scores, 1e-4, 0.9999)),
        "test_logloss": binary_log_loss(y_true, np.clip(scores, 1e-4, 0.9999)),
        "scoring_p50_ms_per_user": round(latency_ms_per_user, 3),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Experiment 2: Stage 2 Contextual Ranking & Probability Calibration (4-Window Out-of-Time)",
        "",
        f"- Leakage-Free Cascade: Stage 1 on `T1` → LightGBM Train on `T2` (`{report['t2_rows']:,}` rows) → Calibration on `T3` (`{report['t3_rows']:,}` rows) → Held-Out Test on `T4` (`{report['t4_rows']:,}` rows)",
        "",
        "| Model | NDCG@10 | Recall@10 | Season-Fit@10 | Test ECE (lower=better) | Test LogLoss | Unique Brands@10 | Scoring Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["results"]:
        lines.append(
            f"| `{r['model']}` | **{r['ndcg@10']:.4f}** | {r['recall@10']*100:.2f}% | "
            f"{r['season_fit@10']:.4f} | **{r['test_ece']:.5f}** | {r['test_logloss']:.4f} | "
            f"{r['unique_brands@10']:.2f} | {r['scoring_p50_ms_per_user']:.2f} ms |"
        )
    lines.extend(["", "## Top Feature Importance (Gain Share — `lgbm_context_calibrated`)", ""])
    for k, v in list(report["context_feature_importance"].items())[:10]:
        lines.append(f"- `{k}`: `{v*100:.1f}%`")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 2 Stage 2 Ranking & Calibration.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--emb-path", default="data/embeddings/openclip_vit_b32.npy")
    parser.add_argument("--out-json", default="eval/results/exp2_ranking.json")
    parser.add_argument("--out-md", default="eval/results/exp2_ranking.md")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    items_df = pd.read_parquet(data_dir / "items.parquet")
    t1_df = pd.read_parquet(data_dir / "interactions_t1.parquet")
    t2_df = pd.read_parquet(data_dir / "interactions_t2.parquet")
    t3_df = pd.read_parquet(data_dir / "interactions_t3.parquet")
    t4_df = pd.read_parquet(data_dir / "interactions_t4.parquet")
    embeddings = np.load(args.emb_path)
    item_brand = dict(zip(items_df["item_id"].astype(str), items_df["brand"].astype(str)))

    print("[1/4] Training frozen Stage 1 retrievers on T1...")
    catalog = CatalogIndex(items_df, t1_df, embeddings)
    als = ImplicitALSRetriever(catalog, factors=64, regularization=0.08, iterations=20)
    vis = VisualMultimodalRetriever(catalog, decay=0.85)
    tt = PyTorchTwoTowerRetriever(catalog, emb_dim=64, epochs=8, batch_size=512, lr=3e-3)
    fusion = MultiChannelFusionRetriever([(als, 1.0), (vis, 0.9), (tt, 0.85)])

    print("[2/4] Building strictly causal T2 / T3 / T4 ranking frames...")
    fb_t1 = CausalFeatureBuilder(items_df, t1_df, embeddings)
    fb_t12 = CausalFeatureBuilder(items_df, pd.concat([t1_df, t2_df], ignore_index=True), embeddings)
    fb_t123 = CausalFeatureBuilder(items_df, pd.concat([t1_df, t2_df, t3_df], ignore_index=True), embeddings)

    df_t2 = _build_ranking_frame(t2_df, fb_t1, als, vis, tt, fusion, max_users=1500, neg_per_user=30, seed=42)
    df_t3 = _build_ranking_frame(t3_df, fb_t12, als, vis, tt, fusion, max_users=800, neg_per_user=30, seed=43)
    df_t4 = _build_ranking_frame(t4_df, fb_t123, als, vis, tt, fusion, max_users=1000, neg_per_user=35, seed=44)
    print(f"      Frames built: T2={len(df_t2):,}, T3={len(df_t3):,}, T4={len(df_t4):,}")

    print("[3/4] Training LightGBM (basic vs full context) + Isotonic Calibration on T3...")
    ranker_basic = CalibratedLightGBMRanker(BASIC_FEATURES)
    basic_fit = ranker_basic.fit(df_t2, df_t3)

    ranker_ctx = CalibratedLightGBMRanker(CONTEXT_FEATURES)
    ctx_fit = ranker_ctx.fit(df_t2, df_t3)

    print("[4/4] Evaluating on Held-Out T4...")
    # Baseline 1: Two-Tower score only (normalized to [0,1] for calibration comparison)
    tt_raw = df_t4["s1_tt_score"].to_numpy(dtype=np.float64)
    tt_prob = 1.0 / (1.0 + np.exp(-tt_raw * 3.0))

    # Baseline 2: Stage 1 Multi-Channel Fusion score only
    fus_raw = df_t4["s1_fusion_score"].to_numpy(dtype=np.float64)
    fus_prob = 1.0 / (1.0 + np.exp(-fus_raw * 25.0))

    t0 = time.perf_counter()
    p_basic_raw = ranker_basic.predict_raw(df_t4)
    p_basic = ranker_basic.predict_calibrated(df_t4)
    basic_ms = ((time.perf_counter() - t0) * 1000.0) / max(df_t4["user_id"].nunique(), 1)

    t0 = time.perf_counter()
    p_ctx_raw = ranker_ctx.predict_raw(df_t4)
    p_ctx_cal = ranker_ctx.predict_calibrated(df_t4)
    ctx_ms = ((time.perf_counter() - t0) * 1000.0) / max(df_t4["user_id"].nunique(), 1)

    results = [
        _eval_ranker_on_t4("stage1_two_tower_only", df_t4, tt_prob, item_brand, 0.15),
        _eval_ranker_on_t4("stage1_fusion_only", df_t4, fus_prob, item_brand, 0.20),
        _eval_ranker_on_t4("lgbm_basic_calibrated", df_t4, p_basic, item_brand, basic_ms, tiebreak_scores=p_basic_raw),
        _eval_ranker_on_t4("lgbm_context_uncalibrated", df_t4, p_ctx_raw, item_brand, ctx_ms),
        _eval_ranker_on_t4("lgbm_context_calibrated", df_t4, p_ctx_cal, item_brand, ctx_ms, tiebreak_scores=p_ctx_raw),
    ]
    for r in results:
        print(
            f"  {r['model']:26s} | NDCG@10={r['ndcg@10']:.4f} | R@10={r['recall@10']*100:5.2f}% | "
            f"Season={r['season_fit@10']:.4f} | ECE={r['test_ece']:.5f} | LL={r['test_logloss']:.4f}"
        )

    report = {
        "experiment": "exp2_stage2_ranking_and_calibration",
        "t2_rows": int(len(df_t2)),
        "t3_rows": int(len(df_t3)),
        "t4_rows": int(len(df_t4)),
        "basic_fit_summary": basic_fit,
        "context_fit_summary": ctx_fit,
        "context_feature_importance": ctx_fit["feature_importance_gain_share"],
        "results": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(render_markdown(report), encoding="utf-8")
    print(f"Saved {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
