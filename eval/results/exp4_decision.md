# Experiment 4: Stage 3 Decision Model (Bandit + Multi-Objective Slate Simulation)

- Mode: **Semi-Synthetic Online Bandit Simulator** (Position-Based Examination `1/log2(rank+1)` + held-out Oracle response over `600` T4 user sessions)

| Policy | CTR / Session | Expected Margin / Session | Season-Fit@10 | Unique Brands@10 | Max Brand Share | Cold-Start Impr % | Cold-Start Clicks | Core-Size Stockout % | Avg Regret |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_ctr` | 0.4350 | **0.1435** | 0.6752 | **8.47** | 0.222 | **0.00%** | 0 | 2.47% | 0.0544 |
| `mmr_diversity` | 0.4283 | **0.1471** | 0.7182 | **9.31** | 0.155 | **1.03%** | 0 | 2.05% | 0.0631 |
| `linucb_slate` | 0.4533 | **0.1808** | 0.9508 | **8.77** | 0.184 | **19.53%** | 11 | 0.18% | 0.0501 |
| `thompson_slate` | 0.4533 | **0.1797** | 0.9498 | **8.80** | 0.183 | **19.53%** | 11 | 0.18% | 0.0499 |
