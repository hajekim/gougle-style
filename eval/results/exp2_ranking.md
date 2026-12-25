# Experiment 2: Stage 2 Contextual Ranking & Probability Calibration (4-Window Out-of-Time)

- Leakage-Free Cascade: Stage 1 on `T1` → LightGBM Train on `T2` (`47,302` rows) → Calibration on `T3` (`25,227` rows) → Held-Out Test on `T4` (`36,752` rows)

| Model | NDCG@10 | Recall@10 | Season-Fit@10 | Test ECE (lower=better) | Test LogLoss | Unique Brands@10 | Scoring Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_two_tower_only` | **0.0474** | 9.26% | 0.7034 | **0.57772** | 1.1952 | 8.31 | 0.15 ms |
| `stage1_fusion_only` | **0.0466** | 8.60% | 0.7024 | **0.77451** | 4.5868 | 8.17 | 0.20 ms |
| `lgbm_basic_calibrated` | **0.3202** | 47.92% | 0.6785 | **0.00741** | 0.1809 | 9.69 | 0.01 ms |
| `lgbm_context_uncalibrated` | **0.3270** | 48.86% | 0.7053 | **0.01499** | 0.1930 | 9.85 | 0.01 ms |
| `lgbm_context_calibrated` | **0.3270** | 48.86% | 0.7053 | **0.00877** | 0.2097 | 9.85 | 0.01 ms |

## Top Feature Importance (Gain Share — `lgbm_context_calibrated`)

- `s1_fusion_score`: `34.1%`
- `item_rating_num_log`: `17.5%`
- `item_pop_log`: `16.6%`
- `is_cold_start`: `7.1%`
- `s1_als_score`: `6.9%`
- `s1_tt_score`: `4.5%`
- `category_affinity`: `4.3%`
- `season_fit`: `2.5%`
- `visual_sim_recent`: `1.9%`
- `item_avg_rating`: `1.5%`
