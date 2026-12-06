# SciGraph-RL Evaluation Summary

Phase 2 (historical) and Phase 3 (updated-tool re-run) are reported separately. Legacy filenames default to historical; explicit JSON phase metadata or --phase3-methods marks re-runs. New/custom filenames without provenance are unconfirmed candidates, not certified updated-tool runs.

95% percentile bootstrap CIs use 2,000 deterministic draws (seed 42), resampling primary-anchor paper clusters with replacement and retaining all questions in each drawn cluster. Multi-paper questions use their first dataset paper_id as anchor. Predictions are joined to dataset items by sample_id, never by predicted/cited papers. The target is nine unseen papers; partial coverage is labeled k/9. Missing cluster mappings or fewer than two observed clusters make CIs unavailable. Intervals describe the observed run, not variation over training seeds.

## SciRoute-MMBench (N=69; 9 unseen papers)

| Method | Phase | Init | N | Papers | Accuracy [95% CI] | Evidence F1 [95% CI] | Avg cost [95% CI] | VLM calls [95% CI] | Steps | Format OK |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| B1: Flat Text RAG | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.014 [0.000, 0.045] | 0.012 [0.000, 0.033] | 0.050 [0.050, 0.050] | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| B2 (k=1) | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.261 [0.095, 0.419] | 0.432 [0.247, 0.590] | 1.100 [1.100, 1.100] | 1.000 [1.000, 1.000] | 2.000 | 1.000 |
| B2 (k=2) | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.232 [0.109, 0.345] | 0.406 [0.319, 0.486] | 2.100 [2.100, 2.100] | 2.000 [2.000, 2.000] | 3.000 | 1.000 |
| B2 (k=3) | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.246 [0.119, 0.369] | 0.422 [0.312, 0.551] | 3.100 [3.100, 3.100] | 3.000 [3.000, 3.000] | 4.000 | 1.000 |
| B3: Prompt ReAct | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.188 [0.081, 0.300] | 0.014 [0.000, 0.051] | 0.464 [0.314, 0.633] | 0.333 [0.195, 0.500] | 2.333 | 0.246 |
| B3: Prompt ReAct (b3_p3) | Phase 3 (updated-tool re-run) | p3 | 69 | 9/9 | 0.246 [0.118, 0.373] | 0.014 [0.000, 0.041] | 0.404 [0.274, 0.540] | 0.290 [0.175, 0.424] | 2.130 | 0.290 |
| B4_simplified (historical b4_grpo) | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.652 [0.532, 0.808] | 0.952 [0.901, 1.000] | 0.480 [0.378, 0.611] | 0.348 [0.244, 0.482] | 2.507 | 0.986 |
| B4_matched (b4_matched_clean) | Phase 3 (updated-tool re-run) | clean | 69 | 9/9 | 0.725 [0.608, 0.824] | 0.908 [0.828, 0.972] | 0.264 [0.197, 0.341] | 0.130 [0.066, 0.210] | 2.275 | 0.927 |
| B4_matched (b4_matched_exploratory) | Phase 3 (updated-tool re-run) | exploratory | 69 | 9/9 | 0.710 [0.620, 0.804] | 0.932 [0.865, 0.981] | 0.392 [0.281, 0.520] | 0.261 [0.146, 0.396] | 2.377 | 0.942 |
| B5_clean | Phase 3 (updated-tool re-run) | clean | 69 | 9/9 | 0.739 [0.646, 0.824] | 0.942 [0.881, 0.984] | 0.715 [0.594, 0.850] | 0.565 [0.450, 0.706] | 2.899 | 0.797 |
| B5_exploratory | Phase 3 (updated-tool re-run) | exploratory | 69 | 9/9 | 0.725 [0.625, 0.833] | 0.913 [0.815, 0.986] | 0.917 [0.826, 1.037] | 0.783 [0.689, 0.907] | 2.957 | 0.783 |
| B5: SFT | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.638 [0.527, 0.776] | 0.937 [0.882, 0.986] | 0.480 [0.378, 0.611] | 0.348 [0.244, 0.482] | 2.507 | 0.986 |
| Ours (gamma=1.2) | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.638 [0.527, 0.776] | 0.937 [0.882, 0.986] | 0.480 [0.378, 0.611] | 0.348 [0.244, 0.482] | 2.507 | 0.986 |
| Ours (gamma=1.5) (ours_g15_exploratory) | Phase 3 (updated-tool re-run) | exploratory | 69 | 9/9 | 0.696 [0.600, 0.810] | 0.913 [0.827, 0.972] | 0.173 [0.125, 0.231] | 0.043 [0.000, 0.100] | 2.145 | 0.971 |
| Ours (gamma=0.5) | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.638 [0.527, 0.776] | 0.937 [0.882, 0.986] | 0.480 [0.378, 0.611] | 0.348 [0.244, 0.482] | 2.507 | 0.986 |
| Ours (gamma=0.5) (ours_grpo_clean) | Phase 3 (updated-tool re-run) | clean | 69 | 9/9 | 0.739 [0.672, 0.810] | 0.918 [0.839, 0.975] | 0.333 [0.254, 0.445] | 0.203 [0.120, 0.321] | 2.319 | 0.971 |
| Ours (gamma=0.5) (ours_grpo_exploratory) | Phase 3 (updated-tool re-run) | exploratory | 69 | 9/9 | 0.710 [0.615, 0.807] | 0.918 [0.827, 0.978] | 0.188 [0.140, 0.259] | 0.058 [0.011, 0.133] | 2.174 | 0.986 |
| Ours w/o edges | Phase 2 (historical; legacy filename) | unspecified | 69 | 9/9 | 0.609 [0.486, 0.768] | 0.749 [0.614, 0.852] | 0.480 [0.378, 0.611] | 0.348 [0.244, 0.482] | 2.507 | 0.986 |
| Ours w/o edges (ours_no_edges_clean) | Phase 3 (updated-tool re-run) | clean | 69 | 9/9 | 0.667 [0.608, 0.733] | 0.686 [0.494, 0.814] | 0.454 [0.365, 0.563] | 0.319 [0.230, 0.431] | 2.522 | 0.957 |

### Category accuracy

| Method | L1_equation_lookup | L1_figure_grounding | L1_table_argmax | L1_table_diff | L2_citation_hop | L2_cross_paper_table |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1: Flat Text RAG | 0.000 | 0.042 | 0.000 | 0.000 | 0.000 | 0.000 |
| B2 (k=1) | 0.273 | 0.083 | 0.214 | 0.714 | 0.000 | 0.000 |
| B2 (k=2) | 0.273 | 0.125 | 0.071 | 0.643 | 0.000 | 0.000 |
| B2 (k=3) | 0.273 | 0.042 | 0.143 | 0.786 | 0.000 | 0.000 |
| B3: Prompt ReAct | 0.091 | 0.458 | 0.071 | 0.000 | 0.000 | 0.000 |
| B3: Prompt ReAct (b3_p3) | 0.000 | 0.500 | 0.071 | 0.000 | 0.667 | 0.667 |
| B4_simplified (historical b4_grpo) | 1.000 | 0.958 | 0.071 | 0.714 | 0.000 | 0.000 |
| B4_matched (b4_matched_clean) | 1.000 | 0.875 | 0.286 | 0.929 | 0.333 | 0.000 |
| B4_matched (b4_matched_exploratory) | 0.909 | 0.917 | 0.286 | 0.929 | 0.000 | 0.000 |
| B5_clean | 1.000 | 0.917 | 0.286 | 0.929 | 0.333 | 0.000 |
| B5_exploratory | 0.909 | 0.917 | 0.286 | 0.857 | 0.667 | 0.000 |
| B5: SFT | 1.000 | 0.917 | 0.071 | 0.714 | 0.000 | 0.000 |
| Ours (gamma=1.2) | 1.000 | 0.917 | 0.071 | 0.714 | 0.000 | 0.000 |
| Ours (gamma=1.5) (ours_g15_exploratory) | 0.909 | 0.917 | 0.214 | 0.929 | 0.000 | 0.000 |
| Ours (gamma=0.5) | 1.000 | 0.917 | 0.071 | 0.714 | 0.000 | 0.000 |
| Ours (gamma=0.5) (ours_grpo_clean) | 1.000 | 0.917 | 0.286 | 0.929 | 0.333 | 0.000 |
| Ours (gamma=0.5) (ours_grpo_exploratory) | 0.909 | 0.917 | 0.214 | 0.929 | 0.333 | 0.000 |
| Ours w/o edges | 0.909 | 0.875 | 0.071 | 0.714 | 0.000 | 0.000 |
| Ours w/o edges (ours_no_edges_clean) | 0.909 | 0.750 | 0.286 | 0.929 | 0.333 | 0.000 |

### Paired comparisons (Ours minus comparator)

Only identical sample_id sets, paper assignments, provenance cohorts and initialization labels are paired. No unmatched questions or historical/current cohorts are silently pooled. Positive cost/VLM differences mean higher cost.

| Pair | Metric | Difference [95% CI] | P(bootstrap difference > 0) | N | Papers |
| :--- | :--- | :--- | ---: | ---: | ---: |
| ours_g12 vs b5_sft | acc | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_g12 vs b5_sft | evid_f1 | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_g12 vs b5_sft | total_cost | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_g12 vs b5_sft | vlm_calls | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_g15_exploratory vs b4_matched_exploratory | acc | -0.014 [-0.059, 0.034] | 0.177 | 69 | 9/9 |
| ours_g15_exploratory vs b4_matched_exploratory | evid_f1 | -0.019 [-0.054, 0.000] | 0.000 | 69 | 9/9 |
| ours_g15_exploratory vs b4_matched_exploratory | total_cost | -0.219 [-0.339, -0.123] | 0.000 | 69 | 9/9 |
| ours_g15_exploratory vs b4_matched_exploratory | vlm_calls | -0.217 [-0.339, -0.123] | 0.000 | 69 | 9/9 |
| ours_g15_exploratory vs b5_exploratory | acc | -0.029 [-0.093, 0.031] | 0.133 | 69 | 9/9 |
| ours_g15_exploratory vs b5_exploratory | evid_f1 | 0.000 [-0.049, 0.056] | 0.526 | 69 | 9/9 |
| ours_g15_exploratory vs b5_exploratory | total_cost | -0.743 [-0.887, -0.621] | 0.000 | 69 | 9/9 |
| ours_g15_exploratory vs b5_exploratory | vlm_calls | -0.739 [-0.883, -0.614] | 0.000 | 69 | 9/9 |
| ours_grpo vs b5_sft | acc | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_grpo vs b5_sft | evid_f1 | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_grpo vs b5_sft | total_cost | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_grpo vs b5_sft | vlm_calls | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_grpo_clean vs b4_matched_clean | acc | 0.014 [-0.039, 0.077] | 0.549 | 69 | 9/9 |
| ours_grpo_clean vs b4_matched_clean | evid_f1 | 0.010 [0.000, 0.027] | 0.657 | 69 | 9/9 |
| ours_grpo_clean vs b4_matched_clean | total_cost | 0.070 [-0.003, 0.157] | 0.969 | 69 | 9/9 |
| ours_grpo_clean vs b4_matched_clean | vlm_calls | 0.072 [0.000, 0.158] | 0.969 | 69 | 9/9 |
| ours_grpo_clean vs b5_clean | acc | 0.000 [-0.039, 0.037] | 0.353 | 69 | 9/9 |
| ours_grpo_clean vs b5_clean | evid_f1 | -0.024 [-0.050, 0.000] | 0.000 | 69 | 9/9 |
| ours_grpo_clean vs b5_clean | total_cost | -0.382 [-0.492, -0.276] | 0.000 | 69 | 9/9 |
| ours_grpo_clean vs b5_clean | vlm_calls | -0.362 [-0.468, -0.265] | 0.000 | 69 | 9/9 |
| ours_grpo_exploratory vs b4_matched_exploratory | acc | 0.000 [-0.041, 0.038] | 0.358 | 69 | 9/9 |
| ours_grpo_exploratory vs b4_matched_exploratory | evid_f1 | -0.014 [-0.050, 0.000] | 0.000 | 69 | 9/9 |
| ours_grpo_exploratory vs b4_matched_exploratory | total_cost | -0.204 [-0.297, -0.119] | 0.000 | 69 | 9/9 |
| ours_grpo_exploratory vs b4_matched_exploratory | vlm_calls | -0.203 [-0.298, -0.119] | 0.000 | 69 | 9/9 |
| ours_grpo_exploratory vs b5_exploratory | acc | -0.014 [-0.050, 0.000] | 0.000 | 69 | 9/9 |
| ours_grpo_exploratory vs b5_exploratory | evid_f1 | 0.005 [-0.045, 0.058] | 0.582 | 69 | 9/9 |
| ours_grpo_exploratory vs b5_exploratory | total_cost | -0.728 [-0.856, -0.621] | 0.000 | 69 | 9/9 |
| ours_grpo_exploratory vs b5_exploratory | vlm_calls | -0.725 [-0.852, -0.614] | 0.000 | 69 | 9/9 |
| ours_no_edges vs b5_sft | acc | -0.029 [-0.079, 0.030] | 0.076 | 69 | 9/9 |
| ours_no_edges vs b5_sft | evid_f1 | -0.188 [-0.296, -0.111] | 0.000 | 69 | 9/9 |
| ours_no_edges vs b5_sft | total_cost | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_no_edges vs b5_sft | vlm_calls | 0.000 [0.000, 0.000] | 0.000 | 69 | 9/9 |
| ours_no_edges_clean vs b4_matched_clean | acc | -0.058 [-0.164, 0.040] | 0.100 | 69 | 9/9 |
| ours_no_edges_clean vs b4_matched_clean | evid_f1 | -0.222 [-0.379, -0.110] | 0.000 | 69 | 9/9 |
| ours_no_edges_clean vs b4_matched_clean | total_cost | 0.191 [0.111, 0.302] | 1.000 | 69 | 9/9 |
| ours_no_edges_clean vs b4_matched_clean | vlm_calls | 0.188 [0.109, 0.297] | 1.000 | 69 | 9/9 |
| ours_no_edges_clean vs b5_clean | acc | -0.072 [-0.164, 0.000] | 0.022 | 69 | 9/9 |
| ours_no_edges_clean vs b5_clean | evid_f1 | -0.256 [-0.403, -0.152] | 0.000 | 69 | 9/9 |
| ours_no_edges_clean vs b5_clean | total_cost | -0.261 [-0.353, -0.159] | 0.000 | 69 | 9/9 |
| ours_no_edges_clean vs b5_clean | vlm_calls | -0.246 [-0.333, -0.153] | 0.000 | 69 | 9/9 |

## sciroute_dual_visual (independent supplemental evaluation; 9 unseen papers)

| Method | Phase | Init | N | Papers | Accuracy [95% CI] | Evidence F1 [95% CI] | Avg cost [95% CI] | VLM calls [95% CI] | Steps | Format OK |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| B3: Prompt ReAct (b3_p3) | Phase 3 (updated-tool re-run) | p3 | 22 | 1/9 | 0.273 [CI unavailable] | 0.000 [CI unavailable] | 0.418 [CI unavailable] | 0.182 [CI unavailable] | 3.546 | 0.000 |
| B4_matched (b4_matched_clean) | Phase 3 (updated-tool re-run) | clean | 22 | 1/9 | 0.818 [CI unavailable] | 0.909 [CI unavailable] | 0.423 [CI unavailable] | 0.273 [CI unavailable] | 2.273 | 0.818 |
| B4_matched (b4_matched_exploratory) | Phase 3 (updated-tool re-run) | exploratory | 22 | 1/9 | 0.909 [CI unavailable] | 0.955 [CI unavailable] | 0.196 [CI unavailable] | 0.045 [CI unavailable] | 2.046 | 0.955 |
| B5_clean | Phase 3 (updated-tool re-run) | clean | 22 | 1/9 | 0.136 [CI unavailable] | 0.227 [CI unavailable] | 0.543 [CI unavailable] | 0.227 [CI unavailable] | 6.409 | 0.136 |
| B5_exploratory | Phase 3 (updated-tool re-run) | exploratory | 22 | 1/9 | 0.409 [CI unavailable] | 0.455 [CI unavailable] | 0.457 [CI unavailable] | 0.182 [CI unavailable] | 5.227 | 0.636 |
| Ours (gamma=1.5) (ours_g15_exploratory) | Phase 3 (updated-tool re-run) | exploratory | 22 | 1/9 | 0.864 [CI unavailable] | 1.000 [CI unavailable] | 0.150 [CI unavailable] | 0.000 [CI unavailable] | 2.000 | 1.000 |
| Ours (gamma=0.5) (ours_grpo_clean) | Phase 3 (updated-tool re-run) | clean | 22 | 1/9 | 0.909 [CI unavailable] | 1.000 [CI unavailable] | 0.150 [CI unavailable] | 0.000 [CI unavailable] | 2.000 | 1.000 |
| Ours (gamma=0.5) (ours_grpo_exploratory) | Phase 3 (updated-tool re-run) | exploratory | 22 | 1/9 | 0.909 [CI unavailable] | 1.000 [CI unavailable] | 0.150 [CI unavailable] | 0.000 [CI unavailable] | 2.000 | 1.000 |

### Category accuracy

| Method | L1_dual_modal |
| :--- | ---: |
| B3: Prompt ReAct (b3_p3) | 0.273 |
| B4_matched (b4_matched_clean) | 0.818 |
| B4_matched (b4_matched_exploratory) | 0.909 |
| B5_clean | 0.136 |
| B5_exploratory | 0.409 |
| Ours (gamma=1.5) (ours_g15_exploratory) | 0.864 |
| Ours (gamma=0.5) (ours_grpo_clean) | 0.909 |
| Ours (gamma=0.5) (ours_grpo_exploratory) | 0.909 |

### Paired comparisons (Ours minus comparator)

Only identical sample_id sets, paper assignments, provenance cohorts and initialization labels are paired. No unmatched questions or historical/current cohorts are silently pooled. Positive cost/VLM differences mean higher cost.

| Pair | Metric | Difference [95% CI] | P(bootstrap difference > 0) | N | Papers |
| :--- | :--- | :--- | ---: | ---: | ---: |

Paired statistics unavailable: no compatible complete prediction pairs with at least two paper clusters.

## M3SciQA (N=50 target)

| Method | Phase | N | Accuracy | Token F1 | MRR | reference_only_mrr | joint_paper_recall | Recall@3 | Evidence F1 | Avg VLM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1: Flat Text RAG | Phase 2 (historical; legacy filename) | 50 | 0.292 | 0.318 | 0.831 | N/A | N/A | 0.420 | 0.387 | 0.000 |
| B2 (k=2) | Phase 2 (historical; legacy filename) | 50 | 0.182 | 0.186 | 0.954 | N/A | N/A | 0.640 | 0.207 | 2.000 |
| B3: Prompt ReAct | Phase 2 (historical; legacy filename) | 50 | 0.172 | 0.180 | 0.588 | N/A | N/A | 0.340 | 0.082 | 0.360 |
| B3: Prompt ReAct (b3_p3) | Phase 3 (updated-tool re-run) | 50 | 0.181 | 0.188 | 0.522 | 0.392 | 0.100 | 0.280 | 0.026 | 0.360 |
| B4_simplified (historical b4_grpo) | Phase 2 (historical; legacy filename) | 50 | 0.083 | 0.090 | 0.000 | N/A | N/A | 0.000 | 0.000 | 0.000 |
| B4_matched (b4_matched_clean) | Phase 3 (updated-tool re-run) | 50 | 0.215 | 0.220 | 0.699 | 0.579 | 0.000 | 0.370 | 0.276 | 0.100 |
| B4_matched (b4_matched_exploratory) | Phase 3 (updated-tool re-run) | 50 | 0.177 | 0.178 | 0.631 | 0.591 | 0.000 | 0.320 | 0.267 | 0.300 |
| B5_clean | Phase 3 (updated-tool re-run) | 50 | 0.216 | 0.223 | 0.734 | 0.574 | 0.020 | 0.370 | 0.290 | 0.420 |
| B5_exploratory | Phase 3 (updated-tool re-run) | 50 | 0.245 | 0.253 | 0.737 | 0.577 | 0.000 | 0.380 | 0.263 | 1.040 |
| B5: SFT | Phase 2 (historical; legacy filename) | 50 | 0.082 | 0.090 | 0.000 | N/A | N/A | 0.000 | 0.000 | 0.020 |
| Ours (gamma=1.5) (ours_g15_exploratory) | Phase 3 (updated-tool re-run) | 50 | 0.165 | 0.167 | 0.595 | 0.535 | 0.000 | 0.310 | 0.233 | 0.080 |
| Ours (gamma=0.5) | Phase 2 (historical; legacy filename) | 50 | 0.091 | 0.099 | 0.000 | N/A | N/A | 0.000 | 0.000 | 0.020 |
| Ours (gamma=0.5) (ours_grpo_clean) | Phase 3 (updated-tool re-run) | 50 | 0.221 | 0.227 | 0.533 | 0.513 | 0.000 | 0.280 | 0.250 | 0.140 |
| Ours (gamma=0.5) (ours_grpo_exploratory) | Phase 3 (updated-tool re-run) | 50 | 0.173 | 0.175 | 0.588 | 0.528 | 0.000 | 0.300 | 0.263 | 0.220 |

Missing historical metrics are N/A, never zero-filled.

## PaperScope (N=40 target)

Restricted-index / anchor-scope disclaimer: this benchmark searches a restricted index of titles and concept hubs, within the supplied corpus/anchor scope. These are multi-document retrieval metrics, not full-text QA or unrestricted scientific search.

| Method | Phase | N | Paper recall | Paper F1 | MRR | Token F1 | EM | Avg cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1: Flat Text RAG | Phase 2 (historical; legacy filename) | 40.0 | 0.046 | 0.040 | N/A | 0.037 | 0.000 | 0.050 |
| B3: Prompt ReAct | Phase 2 (historical; legacy filename) | 40.0 | 0.129 | 0.100 | N/A | 0.016 | 0.000 | 0.347 |
| B3: Prompt ReAct (b3_p3) | Phase 3 (updated-tool re-run) | 40.0 | 0.159 | 0.124 | 0.190 | 0.020 | 0.000 | 0.482 |
| B4_simplified (historical b4_grpo) | Phase 2 (historical; legacy filename) | 40.0 | 0.000 | 0.000 | N/A | 0.031 | 0.000 | 0.101 |
| B4_matched (b4_matched_clean) | Phase 3 (updated-tool re-run) | 40.0 | 0.350 | 0.316 | 0.300 | 0.069 | 0.025 | 0.296 |
| B4_matched (b4_matched_exploratory) | Phase 3 (updated-tool re-run) | 40.0 | 0.310 | 0.276 | 0.181 | 0.034 | 0.025 | 0.378 |
| B5_clean | Phase 3 (updated-tool re-run) | 40.0 | 0.080 | 0.073 | 0.046 | 0.036 | 0.000 | 0.396 |
| B5_exploratory | Phase 3 (updated-tool re-run) | 40.0 | 0.080 | 0.073 | 0.062 | 0.030 | 0.000 | 0.458 |
| B5: SFT | Phase 2 (historical; legacy filename) | 40.0 | 0.000 | 0.000 | N/A | 0.031 | 0.000 | 0.102 |
| Ours (gamma=1.5) (ours_g15_exploratory) | Phase 3 (updated-tool re-run) | 40.0 | 0.345 | 0.306 | 0.254 | 0.068 | 0.000 | 0.259 |
| Ours (gamma=0.5) | Phase 2 (historical; legacy filename) | 40.0 | 0.000 | 0.000 | N/A | 0.031 | 0.000 | 0.099 |
| Ours (gamma=0.5) (ours_grpo_clean) | Phase 3 (updated-tool re-run) | 40.0 | 0.415 | 0.345 | 0.287 | 0.098 | 0.025 | 0.289 |
| Ours (gamma=0.5) (ours_grpo_exploratory) | Phase 3 (updated-tool re-run) | 40.0 | 0.330 | 0.303 | 0.256 | 0.065 | 0.025 | 0.366 |

## GRPO training (steps 1..36)

Only observed steps are plotted; missing metrics/steps remain absent. Accuracy uses acc/r_ans, never critic/rewards/mean. Rollout metrics take precedence over matching log metrics. Training filenames are retained as run labels; filenames alone do not certify Phase 3 provenance.

- b4_matched_clean: 36 observed steps (1..36).
- b4_matched_exploratory: 36 observed steps (1..36).
- b4_uniform: 16 observed steps (1..16).
- dryrun_7b: 1 observed steps (1..1).
- ours_clean: 36 observed steps (1..36).
- ours_exploratory: 36 observed steps (1..36).
- ours_g05: 16 observed steps (1..16).
- ours_g12: 16 observed steps (1..16).
- ours_g15_exploratory: 36 observed steps (1..36).
