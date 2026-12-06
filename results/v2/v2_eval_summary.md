# Phase 4 Step 2A: full v2 checkpoint re-evaluation

Completed method configurations: 11/11. All five datasets are evaluated at max_turns=7, workers=4. The policy servers run sequentially on GPU 2 in `scigraph-rl-train`, with model name `policy`, port 24535, bfloat16, eager execution, Hermes tool parsing, max_model_len=12288, and GPU memory utilization 0.85. The pre-existing VLM service on port 24530 supplies visual calls and live Stage 2.

## Dataset and statistical definitions

| Dataset | Samples | Scope |
|---|---:|---|
| sciroute_v2 | 69 | Nine held-out papers; audited v2 answers; macro expansion in memory |
| sciroute_dual_visual_v2 | 19 | Audited table/figure agreement and disambiguated query conditions |
| sciroute_vision_mandatory_v2 | 17 | Pixel-verified encoding questions with textual nonleakage checks |
| m3sciqa | 50 | Frozen 50-sample OOD split; exact and open-answer denominators separated |
| paperscope_v2 | 40 | 40 frozen questions; corpus-only 500-paper title index plus unsupervised title-term hubs |

95% percentile cluster bootstrap intervals use 10,000 draws with seed 42, resampling nine primary-anchor paper clusters with replacement and retaining all questions within each selected cluster. Multi-paper questions are assigned to their first `paper_ids` entry. Estimates are sample-weighted. Paired intervals align exact sample IDs and use the same paper assignment. These intervals describe the observed inference run; they do not measure training-seed variability. Scores use the harness answer verifier. All rates are fractions, and calls/question is distinct from the fraction of questions with a VLM call. PaperScope contains 40 rows but 36 distinct bare sample IDs: IDs 120, 194, 130, and 66 each recur in two different categories. Completeness checks use `(category, sample_id)` for PaperScope and retain all 40 rows.

## SciRoute v2: 9-paper clustered intervals

| Method | N / papers | Accuracy [95% CI] | Evidence F1 [95% CI] | VLM calls/question [95% CI] | Format valid |
|---|---:|---|---|---|---:|
| b1 | 69 / 9 | 0.0290 [0.0000, 0.0833] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 1.0000 |
| b1_fulltext | 69 / 9 | 0.2319 [0.1228, 0.3429] | 0.4976 [0.3333, 0.6126] | 0.0000 [0.0000, 0.0000] | 1.0000 |
| b3 | 69 / 9 | 0.2609 [0.1714, 0.3455] | 0.0290 [0.0000, 0.0794] | 0.3623 [0.1892, 0.5833] | 0.2174 |
| b5_clean | 69 / 9 | 0.6667 [0.5676, 0.7736] | 0.9179 [0.8438, 0.9837] | 0.5652 [0.4474, 0.7097] | 0.7391 |
| b4_matched_clean | 69 / 9 | 0.6087 [0.4677, 0.7692] | 0.8841 [0.7987, 0.9472] | 0.1739 [0.0909, 0.2667] | 0.9130 |
| ours_grpo_clean | 69 / 9 | 0.6522 [0.5286, 0.7843] | 0.9082 [0.8136, 0.9710] | 0.2319 [0.1392, 0.3433] | 0.9420 |
| ours_no_edges_clean | 69 / 9 | 0.5797 [0.4605, 0.6901] | 0.6908 [0.5029, 0.8220] | 0.3188 [0.2297, 0.4310] | 0.9275 |
| b5_exploratory | 69 / 9 | 0.6522 [0.5254, 0.7931] | 0.9227 [0.8690, 0.9662] | 0.8261 [0.6375, 1.0545] | 0.7246 |
| b4_matched_exploratory | 69 / 9 | 0.6377 [0.4923, 0.8000] | 0.9082 [0.8491, 0.9571] | 0.2464 [0.1299, 0.3929] | 0.9275 |
| ours_grpo_exploratory | 69 / 9 | 0.6232 [0.5063, 0.7586] | 0.8841 [0.7929, 0.9540] | 0.1159 [0.0533, 0.1940] | 0.9275 |
| ours_g15_exploratory | 69 / 9 | 0.6232 [0.5063, 0.7586] | 0.8937 [0.8142, 0.9538] | 0.0435 [0.0000, 0.1029] | 0.9420 |

## Paired SciRoute v2 differences: Ours minus comparator

| Init | Comparator | Metric | Difference [95% CI] | P(bootstrap difference > 0) | N / papers |
|---|---|---|---|---:|---:|
| clean | b4_matched_clean | acc | 0.0435 [0.0000, 0.0972] | 0.8967 | 69 / 9 |
| clean | b4_matched_clean | evid_f1 | 0.0242 [0.0000, 0.0489] | 0.9014 | 69 / 9 |
| clean | b4_matched_clean | vlm_calls | 0.0580 [0.0167, 0.1000] | 0.9953 | 69 / 9 |
| clean | b4_matched_clean | latency_sec | 0.2354 [0.0675, 0.4103] | 0.9966 | 69 / 9 |
| clean | b4_matched_clean | total_tokens | 143.7971 [-24.5517, 308.0984] | 0.9557 | 69 / 9 |
| clean | b5_clean | acc | -0.0145 [-0.0548, 0.0345] | 0.1821 | 69 / 9 |
| clean | b5_clean | evid_f1 | -0.0097 [-0.0800, 0.0622] | 0.3795 | 69 / 9 |
| clean | b5_clean | vlm_calls | -0.3333 [-0.4923, -0.1975] | 0.0000 | 69 / 9 |
| clean | b5_clean | latency_sec | -1.5877 [-2.2473, -0.9997] | 0.0000 | 69 / 9 |
| clean | b5_clean | total_tokens | -2022.1884 [-2931.5345, -1176.4906] | 0.0000 | 69 / 9 |
| exploratory | b4_matched_exploratory | acc | -0.0145 [-0.0615, 0.0317] | 0.1877 | 69 / 9 |
| exploratory | b4_matched_exploratory | evid_f1 | -0.0242 [-0.0727, 0.0088] | 0.0789 | 69 / 9 |
| exploratory | b4_matched_exploratory | vlm_calls | -0.1304 [-0.2292, -0.0469] | 0.0011 | 69 / 9 |
| exploratory | b4_matched_exploratory | latency_sec | -0.5519 [-0.9941, -0.2589] | 0.0000 | 69 / 9 |
| exploratory | b4_matched_exploratory | total_tokens | -354.5942 [-694.2308, -93.1867] | 0.0034 | 69 / 9 |
| exploratory | b5_exploratory | acc | -0.0290 [-0.0597, 0.0000] | 0.0000 | 69 / 9 |
| exploratory | b5_exploratory | evid_f1 | -0.0386 [-0.0920, 0.0071] | 0.0412 | 69 / 9 |
| exploratory | b5_exploratory | vlm_calls | -0.7101 [-0.9123, -0.5455] | 0.0000 | 69 / 9 |
| exploratory | b5_exploratory | latency_sec | -2.2313 [-2.8649, -1.6553] | 0.0000 | 69 / 9 |
| exploratory | b5_exploratory | total_tokens | -2553.8551 [-3046.3279, -2105.4000] | 0.0000 | 69 / 9 |

Positive latency, token, and VLM-call differences mean Ours uses more resources. Bootstrap sign probabilities are descriptive and are not multiplicity-adjusted hypothesis-test p-values.

## Dual visual and vision mandatory v2

`vlm_calls` counts attempted inspect_figure_vlm tool invocations, including invalid calls rejected before the VLM client is reached. VLM question rate is the fraction with at least one such attempt. These rates do not certify a successful image inspection. Live HTTP requests are independently audited; cache hits and pre-API validation failures can both reduce HTTP request counts.

| Method | Dual accuracy | Dual calls/question | Dual VLM question rate | Vision accuracy | Vision calls/question | Vision VLM question rate |
|---|---:|---:|---:|---:|---:|---:|
| b1 | 0.1053 | 0.0000 | 0.0000 | 0.2353 | 0.0000 | 0.0000 |
| b1_fulltext | 0.9474 | 0.0000 | 0.0000 | 0.2353 | 0.0000 | 0.0000 |
| b3 | 0.1579 | 0.3684 | 0.3684 | 0.8235 | 1.0000 | 1.0000 |
| b5_clean | 0.2632 | 0.5789 | 0.5789 | 0.5882 | 1.5294 | 1.0000 |
| b4_matched_clean | 0.3684 | 0.0000 | 0.0000 | 0.5294 | 1.1765 | 1.0000 |
| ours_grpo_clean | 0.2632 | 0.1579 | 0.1579 | 0.5294 | 1.2353 | 1.0000 |
| ours_no_edges_clean | 0.2632 | 0.1579 | 0.1579 | 0.4706 | 1.4118 | 1.0000 |
| b5_exploratory | 0.5263 | 0.8947 | 0.8947 | 0.6471 | 1.7059 | 1.0000 |
| b4_matched_exploratory | 0.3684 | 0.0000 | 0.0000 | 0.5294 | 1.0000 | 1.0000 |
| ours_grpo_exploratory | 0.3684 | 0.0000 | 0.0000 | 0.3529 | 1.0000 | 1.0000 |
| ours_g15_exploratory | 0.3684 | 0.0000 | 0.0000 | 0.5294 | 1.0000 | 1.0000 |

## M3SciQA: split answer scores and reference retrieval

The harness rank order is cited papers first, followed by successfully visited papers in chronological tool-observation order, deduplicated by paper. `reference_only_mrr` excludes the anchor from relevant papers but retains it in ranking positions. A separate visit-order-only MRR below removes citation prioritization to make the chronological interpretation explicit. Neither metric sorts paper IDs lexicographically.

| Method | Exact N | exact_match_acc | Open N | token_f1_open | reference_only_mrr (harness) | Visit-order-only reference MRR | Joint paper recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| b1 | 20 | 0.1000 | 30 | 0.4224 | 0.7300 | 0.6707 | 0.0000 |
| b1_fulltext | 20 | 0.0500 | 30 | 0.4606 | 0.7200 | 0.6707 | 0.0200 |
| b3 | 20 | 0.0000 | 30 | 0.2977 | 0.5234 | 0.4698 | 0.0800 |
| b5_clean | 20 | 0.1000 | 30 | 0.3487 | 0.5440 | 0.4453 | 0.0200 |
| b4_matched_clean | 20 | 0.1000 | 30 | 0.2901 | 0.5673 | 0.4859 | 0.0000 |
| ours_grpo_clean | 20 | 0.1500 | 30 | 0.2868 | 0.5667 | 0.5107 | 0.0000 |
| ours_no_edges_clean | 20 | 0.1500 | 30 | 0.2987 | 0.5567 | 0.4907 | 0.0000 |
| b5_exploratory | 20 | 0.1000 | 30 | 0.2987 | 0.5100 | 0.4090 | 0.0000 |
| b4_matched_exploratory | 20 | 0.1000 | 30 | 0.2415 | 0.6200 | 0.5767 | 0.0000 |
| ours_grpo_exploratory | 20 | 0.1000 | 30 | 0.2120 | 0.5167 | 0.4983 | 0.0000 |
| ours_g15_exploratory | 20 | 0.1000 | 30 | 0.2185 | 0.5467 | 0.5333 | 0.0000 |

## Leak-free PaperScope v2 retrieval

This benchmark uses titles and unsupervised title-term hubs, so retrieval is the primary interpretable outcome. Full scientific answer content is not present in the index. Recall/F1 use all deduplicated ranked papers; MRR uses the first relevant paper in harness order. The harness includes declared citations even when those nodes were not visited. Strict visit-order-only metrics are supplied alongside the unchanged harness metrics to expose this distinction. The corpus-only graph rebuild check establishes index nonleakage; it does not validate generated citations.

| Method | Paper recall (harness) | Paper F1 (harness) | MRR (harness) | Visit-only recall | Visit-only F1 | Visit-only MRR | Answer exact match | Answer token F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b1 | 0.0250 | 0.0223 | 0.0550 | 0.0250 | 0.0227 | 0.0613 | 0.0000 | 0.0272 |
| b1_fulltext | 0.0362 | 0.0323 | 0.0592 | 0.0362 | 0.0323 | 0.0938 | 0.0000 | 0.0323 |
| b3 | 0.1388 | 0.1039 | 0.1782 | 0.1388 | 0.1228 | 0.3569 | 0.0000 | 0.0250 |
| b5_clean | 0.0100 | 0.0068 | 0.0187 | 0.0100 | 0.0068 | 0.0150 | 0.0000 | 0.0286 |
| b4_matched_clean | 0.0112 | 0.0118 | 0.0333 | 0.0112 | 0.0118 | 0.0146 | 0.0000 | 0.0400 |
| ours_grpo_clean | 0.0200 | 0.0214 | 0.0531 | 0.0200 | 0.0214 | 0.0531 | 0.0000 | 0.0388 |
| ours_no_edges_clean | 0.0150 | 0.0181 | 0.0500 | 0.0150 | 0.0181 | 0.0500 | 0.0000 | 0.0459 |
| b5_exploratory | 0.0050 | 0.0045 | 0.0083 | 0.0050 | 0.0045 | 0.0083 | 0.0000 | 0.0171 |
| b4_matched_exploratory | 0.0150 | 0.0025 | 0.0078 | 0.0150 | 0.0025 | 0.0069 | 0.0000 | 0.0635 |
| ours_grpo_exploratory | 0.0300 | 0.0207 | 0.0578 | 0.0300 | 0.0207 | 0.0403 | 0.0000 | 0.0584 |
| ours_g15_exploratory | 0.0200 | 0.0141 | 0.0278 | 0.0200 | 0.0141 | 0.0278 | 0.0000 | 0.0481 |

## Measured latency and token usage

Latency is wall-clock seconds measured around each complete item at four concurrent workers, including tool work and HTTP requests. Tokens are server-reported prompt plus completion tokens across policy and live VLM requests. Unreported usage remains unknown, never estimated. Each method starts with its own new VLM cache under results/v2; cache hits within a run can reduce live requests. Cache lookup time remains included in measured latency; cache hits consume no new API tokens. No previous Phase 3 cache is loaded.

Within each checkpoint group the same server is reused (B1/B1_fulltext/B3 and clean Ours/no-edges). Default vLLM prefix caching can therefore be warm for later tasks. These are measured deployment latencies, not a controlled cold-cache or dedicated-VLM timing experiment. Server-reported token counts include logical prompt tokens even when a prefix is cached.

| Method | Dataset | avg_latency_sec | avg_vlm_latency_sec | avg_total_tokens | Sum total_tokens (known items) | Usage complete items / N | Dataset elapsed sec |
|---|---|---:|---:|---:|---:|---:|---:|
| b1 | sciroute_v2 | 1.0998 | 0.0000 | 747.7826 | 51597 | 69 / 69 | 19.4000 |
| b1 | sciroute_dual_visual_v2 | 2.3143 | 0.0000 | 864.5263 | 16426 | 19 / 19 | 12.7500 |
| b1 | sciroute_vision_mandatory_v2 | 0.7056 | 0.0000 | 780.4706 | 13268 | 17 / 17 | 3.5700 |
| b1 | m3sciqa | 1.7704 | 0.0000 | 753.7600 | 37688 | 50 / 50 | 22.8800 |
| b1 | paperscope_v2 | 1.8850 | 0.0000 | 508.9000 | 20356 | 40 / 40 | 20.5300 |
| b1_fulltext | sciroute_v2 | 1.1541 | 0.0000 | 1696.2174 | 117039 | 69 / 69 | 20.4400 |
| b1_fulltext | sciroute_dual_visual_v2 | 2.0510 | 0.0000 | 1851.2105 | 35173 | 19 / 19 | 10.4400 |
| b1_fulltext | sciroute_vision_mandatory_v2 | 1.0146 | 0.0000 | 1242.0000 | 21114 | 17 / 17 | 4.7800 |
| b1_fulltext | m3sciqa | 1.8736 | 0.0000 | 894.0400 | 44702 | 50 / 50 | 24.5300 |
| b1_fulltext | paperscope_v2 | 2.1143 | 0.0000 | 542.4500 | 21698 | 40 / 40 | 23.0900 |
| b3 | sciroute_v2 | 8.2768 | 0.3260 | 5411.6087 | 373401 | 69 / 69 | 147.0000 |
| b3 | sciroute_dual_visual_v2 | 11.0637 | 0.0000 | 5635.8421 | 107081 | 19 / 19 | 64.6000 |
| b3 | sciroute_vision_mandatory_v2 | 2.0731 | 0.8236 | 3053.5294 | 51910 | 17 / 17 | 9.8200 |
| b3 | m3sciqa | 10.9357 | 0.3848 | 10251.1200 | 512556 | 50 / 50 | 139.4900 |
| b3 | paperscope_v2 | 12.9656 | 0.0000 | 9585.6000 | 383424 | 40 / 40 | 140.8400 |
| b5_clean | sciroute_v2 | 6.5580 | 1.3003 | 8144.5652 | 561975 | 69 / 69 | 115.1800 |
| b5_clean | sciroute_dual_visual_v2 | 6.4093 | 1.4573 | 7248.0526 | 137713 | 19 / 19 | 31.9100 |
| b5_clean | sciroute_vision_mandatory_v2 | 7.0591 | 0.4181 | 9686.8824 | 164677 | 17 / 17 | 38.9600 |
| b5_clean | m3sciqa | 8.0710 | 0.0631 | 12881.5400 | 644077 | 50 / 50 | 105.2000 |
| b5_clean | paperscope_v2 | 9.5477 | 0.0000 | 10304.1750 | 412167 | 40 / 40 | 99.4900 |
| b4_matched_clean | sciroute_v2 | 4.7348 | 0.7468 | 5978.5797 | 412522 | 69 / 69 | 84.1300 |
| b4_matched_clean | sciroute_dual_visual_v2 | 4.0617 | 0.0000 | 4535.8421 | 86181 | 19 / 19 | 20.4100 |
| b4_matched_clean | sciroute_vision_mandatory_v2 | 3.3830 | 0.0887 | 5859.1765 | 99606 | 17 / 17 | 15.2800 |
| b4_matched_clean | m3sciqa | 4.3850 | 0.0000 | 7169.9400 | 358497 | 50 / 50 | 56.5300 |
| b4_matched_clean | paperscope_v2 | 7.7781 | 0.0000 | 8800.2500 | 352010 | 40 / 40 | 90.3300 |
| ours_grpo_clean | sciroute_v2 | 4.9702 | 0.9308 | 6122.3768 | 422444 | 69 / 69 | 87.3400 |
| ours_grpo_clean | sciroute_dual_visual_v2 | 4.0595 | 0.0000 | 4835.1053 | 91867 | 19 / 19 | 20.3500 |
| ours_grpo_clean | sciroute_vision_mandatory_v2 | 3.2128 | 0.0842 | 5869.1765 | 99776 | 17 / 17 | 14.3700 |
| ours_grpo_clean | m3sciqa | 4.0673 | 0.0000 | 6519.3600 | 325968 | 50 / 50 | 53.2500 |
| ours_grpo_clean | paperscope_v2 | 7.2045 | 0.0000 | 8653.1000 | 346124 | 40 / 40 | 83.3400 |
| ours_no_edges_clean | sciroute_v2 | 4.6889 | 0.7211 | 6491.8261 | 447936 | 69 / 69 | 82.3300 |
| ours_no_edges_clean | sciroute_dual_visual_v2 | 3.9705 | 0.0000 | 4842.1053 | 92000 | 19 / 19 | 19.8900 |
| ours_no_edges_clean | sciroute_vision_mandatory_v2 | 3.1943 | 0.0260 | 5887.8235 | 100093 | 17 / 17 | 14.3300 |
| ours_no_edges_clean | m3sciqa | 3.8494 | 0.0000 | 6545.9000 | 327295 | 50 / 50 | 49.1800 |
| ours_no_edges_clean | paperscope_v2 | 7.1033 | 0.0000 | 8444.8250 | 337793 | 40 / 40 | 82.0600 |
| b5_exploratory | sciroute_v2 | 6.3598 | 1.4474 | 8200.0725 | 565805 | 69 / 69 | 113.2100 |
| b5_exploratory | sciroute_dual_visual_v2 | 8.3661 | 2.5422 | 8804.7895 | 167291 | 19 / 19 | 42.0200 |
| b5_exploratory | sciroute_vision_mandatory_v2 | 4.8575 | 0.2306 | 8991.1176 | 152849 | 17 / 17 | 21.3200 |
| b5_exploratory | m3sciqa | 7.7272 | 0.0300 | 12029.7400 | 601487 | 50 / 50 | 100.2800 |
| b5_exploratory | paperscope_v2 | 9.2487 | 0.0000 | 10317.2000 | 412688 | 40 / 40 | 96.5400 |
| b4_matched_exploratory | sciroute_v2 | 4.6804 | 0.7629 | 6000.8116 | 414056 | 69 / 69 | 83.6200 |
| b4_matched_exploratory | sciroute_dual_visual_v2 | 4.1903 | 0.0000 | 4639.7895 | 88156 | 19 / 19 | 21.2800 |
| b4_matched_exploratory | sciroute_vision_mandatory_v2 | 1.5334 | 0.0789 | 2230.2941 | 37915 | 17 / 17 | 8.0000 |
| b4_matched_exploratory | m3sciqa | 4.5859 | 0.0000 | 7355.7200 | 367786 | 50 / 50 | 57.9300 |
| b4_matched_exploratory | paperscope_v2 | 9.9853 | 0.0000 | 9126.5000 | 365060 | 40 / 40 | 104.0600 |
| ours_grpo_exploratory | sciroute_v2 | 4.1285 | 0.3607 | 5646.2174 | 389589 | 69 / 69 | 74.3100 |
| ours_grpo_exploratory | sciroute_dual_visual_v2 | 4.1261 | 0.0000 | 4613.5789 | 87658 | 19 / 19 | 20.5300 |
| ours_grpo_exploratory | sciroute_vision_mandatory_v2 | 2.5763 | 0.0273 | 4372.0588 | 74325 | 17 / 17 | 12.5900 |
| ours_grpo_exploratory | m3sciqa | 4.5118 | 0.0337 | 7396.6400 | 369832 | 50 / 50 | 57.7800 |
| ours_grpo_exploratory | paperscope_v2 | 7.4237 | 0.0000 | 9066.5250 | 362661 | 40 / 40 | 75.9300 |
| ours_g15_exploratory | sciroute_v2 | 3.8189 | 0.0842 | 5349.8696 | 369141 | 69 / 69 | 67.9200 |
| ours_g15_exploratory | sciroute_dual_visual_v2 | 4.2536 | 0.0000 | 4621.1053 | 87801 | 19 / 19 | 21.4900 |
| ours_g15_exploratory | sciroute_vision_mandatory_v2 | 1.6046 | 0.0597 | 2241.0588 | 38098 | 17 / 17 | 8.1400 |
| ours_g15_exploratory | m3sciqa | 4.2266 | 0.0000 | 5935.7000 | 296785 | 50 / 50 | 58.8900 |
| ours_g15_exploratory | paperscope_v2 | 7.8509 | 0.0000 | 8113.6000 | 324544 | 40 / 40 | 85.0400 |

## HTTP and prediction anomalies

| Method | HTTP requests | Non-200 / exceptions | Length-limited responses | Empty answers | Invalid format | Incomplete usage items |
|---|---:|---:|---:|---:|---:|---:|
| b1 | 195 | 0 | 0 | 5 | 1 | 0 |
| b1_fulltext | 195 | 0 | 0 | 4 | 1 | 0 |
| b3 | 803 | 0 | 29 | 0 | 163 | 0 |
| b5_clean | 1159 | 0 | 3 | 0 | 28 | 0 |
| b4_matched_clean | 871 | 0 | 3 | 0 | 16 | 0 |
| ours_grpo_clean | 851 | 0 | 3 | 0 | 23 | 0 |
| ours_no_edges_clean | 859 | 0 | 3 | 0 | 22 | 0 |
| b5_exploratory | 1177 | 0 | 2 | 0 | 35 | 0 |
| b4_matched_exploratory | 847 | 0 | 6 | 0 | 22 | 0 |
| ours_grpo_exploratory | 848 | 0 | 1 | 0 | 19 | 0 |
| ours_g15_exploratory | 759 | 0 | 4 | 0 | 15 | 0 |

Aggregate benchmark verification:
```json
{
  "benchmark_configurations": 11,
  "dataset_evaluations": 55,
  "predictions": 2145,
  "audited_benchmark_requests": 8564,
  "non_200_or_exception_requests": 0,
  "incomplete_usage_items": 0,
  "http_reported_total_tokens": 13201681,
  "prediction_known_total_tokens": 13201681
}
```


| Method | M3SciQA items with unvisited declared node citations / 50 | PaperScope items with unvisited declared node citations / 40 |
|---|---:|---:|
| b1 | 8 | 12 |
| b1_fulltext | 8 | 11 |
| b3 | 14 | 23 |
| b5_clean | 10 | 36 |
| b4_matched_clean | 9 | 34 |
| ours_grpo_clean | 5 | 32 |
| ours_no_edges_clean | 3 | 32 |
| b5_exploratory | 14 | 38 |
| b4_matched_exploratory | 5 | 30 |
| ours_grpo_exploratory | 4 | 34 |
| ours_g15_exploratory | 4 | 33 |

These are node-ID-level checks against successfully visited nodes. A declared paper ID or malformed node ID can fail this check even when another node from that paper was visited. The visit-only retrieval tables use successful observations and do not count unvisited declared citations.


Length-limited response counts by model: b1: {}; b1_fulltext: {}; b3: {"policy": 29}; b5_clean: {"Qwen2.5-VL-7B-Instruct": 1, "policy": 2}; b4_matched_clean: {"policy": 3}; ours_grpo_clean: {"policy": 3}; ours_no_edges_clean: {"policy": 3}; b5_exploratory: {"Qwen2.5-VL-7B-Instruct": 1, "policy": 1}; b4_matched_exploratory: {"policy": 6}; ours_grpo_exploratory: {"policy": 1}; ours_g15_exploratory: {"policy": 4}. A length finish reason means generation reached its output cap; it is not an HTTP/context overflow. For methods with complete item usage, the sum of per-item total_tokens is checked against the independent HTTP-audit usage sum. The exact integer sums and error bodies are retained in v2_statistics.json.

Python string-escape SyntaxWarning counts in evaluation logs: b5_clean=26; ours_no_edges_clean=2; b5_exploratory=12; b4_matched_exploratory=10; ours_grpo_exploratory=6; ours_g15_exploratory=8. These warnings arise while executing generated table Python; they did not abort evaluation. The benchmark artifacts preserve the resulting answers and scores.


## Live Stage-2 survey synthesis

**Manual inspection: synthesis quality failed.** Failed. Numeric bullet-list transcription, no comparative prose or comparison table. All 50 nonempty claims lack inline citations. Eleven empty citation-only lines pass the lexical verifier and falsely satisfy substantive paper coverage. Stage 1 is live and covers all nine papers; Stage 2 is live, HTTP 200, and has no context overflow or exception. No fallback used.

```json
{
  "stage2_http_status": 200,
  "prompt_tokens": 2166,
  "completion_tokens": 1947,
  "total_tokens": 4113,
  "context_limit": 16384,
  "context_overflow": false,
  "genuine_comparative_prose": false,
  "comparison_table_rows": 0,
  "non_list_prose_lines": [],
  "substantive_claims_reported": 61,
  "heading_count": 11,
  "nonempty_claims": 50,
  "nonempty_claims_failed": 50,
  "empty_citation_only_claims": 11,
  "empty_citation_only_passed": 11,
  "error_counts": {
    "missing_citation": 50,
    "ungrounded_number": 45,
    "ungrounded_tokens": 50,
    "ungrounded_numeric_context": 45
  },
  "assessment": "Failed. Numeric bullet-list transcription, no comparative prose or comparison table. All 50 nonempty claims lack inline citations. Eleven empty citation-only lines pass the lexical verifier and falsely satisfy substantive paper coverage. Stage 1 is live and covers all nine papers; Stage 2 is live, HTTP 200, and has no context overflow or exception. No fallback used."
}
```

Stage 1 passed: **True**. Stage 2 mode: `openai_compatible` at `http://127.0.0.1:24530/v1` using `Qwen2.5-VL-7B-Instruct`. Overall verification: **failed**. No local fallback was requested.

```json
{
  "stage2": {
    "mode": "openai_compatible",
    "base_url": "http://127.0.0.1:24530/v1",
    "model": "Qwen2.5-VL-7B-Instruct",
    "error": null,
    "prompt_token_upper_bound": 5017,
    "max_tokens": 4096
  },
  "stage2_http": [
    {
      "timestamp": 1796531867.4039044,
      "method": "post",
      "url": "http://127.0.0.1:24530/v1/chat/completions",
      "model": "Qwen2.5-VL-7B-Instruct",
      "max_tokens": 4096,
      "status_code": 200,
      "usage": {
        "prompt_tokens": 2166,
        "total_tokens": 4113,
        "completion_tokens": 1947,
        "prompt_tokens_details": null,
        "completion_tokens_details": null
      },
      "finish_reasons": [
        "stop"
      ],
      "elapsed_sec": 29.466709852218628
    }
  ],
  "claim_verification": {
    "passed": false,
    "status": "failed",
    "verification_mode": "deterministic_lexical_numeric",
    "checked_claims": 61,
    "substantive_claims": 61,
    "heading_lines": [
      {
        "line": 1,
        "text": "## Comparative Survey of Academic Research Methods, Results, and Limitations",
        "citations": []
      },
      {
        "line": 3,
        "text": "### Comparison of Methods, Results, and Limitations",
        "citations": []
      },
      {
        "line": 5,
        "text": "#### WizardLM Models",
        "citations": []
      },
      {
        "line": 34,
        "text": "#### Offline-IPO and SFT Methods",
        "citations": []
      },
      {
        "line": 43,
        "text": "#### TAGs (Text Adaptation for Graphs)",
        "citations": []
      },
      {
        "line": 50,
        "text": "#### Loss Masking",
        "citations": []
      },
      {
        "line": 55,
        "text": "#### Ablation Study on Data",
        "citations": []
      },
      {
        "line": 63,
        "text": "#### Router-R1-Qwen and FrugalGPT",
        "citations": []
      },
      {
        "line": 68,
        "text": "#### Ablation Predictor",
        "citations": []
      },
      {
        "line": 75,
        "text": "#### Alignment Methods and Feasibility Guarantees",
        "citations": []
      },
      {
        "line": 83,
        "text": "#### Key Differences Between HW-Router and Existing Routing Approaches",
        "citations": []
      }
    ],
    "heading_count": 11,
    "quantitative_claims": 45,
    "failed_claims": 50,
    "cited_node_ids": [
      "2304.12244::tab:ablatio_ckpt",
      "2402.07314::tab:ipo_search",
      "2402.18571::tab:comp",
      "2410.12096::tab:TAGs",
      "2503.09516::tab:loss-mask",
      "2504.20595::tab:abl_data",
      "2506.09033::tab:exp_more_exp",
      "2608.14575::tab:related_work",
      "2608.25992::tab:ablation_predictor"
    ],
    "substantive_cited_node_ids": [
      "2304.12244::tab:ablatio_ckpt",
      "2402.07314::tab:ipo_search",
      "2402.18571::tab:comp",
      "2410.12096::tab:TAGs",
      "2503.09516::tab:loss-mask",
      "2504.20595::tab:abl_data",
      "2506.09033::tab:exp_more_exp",
      "2608.14575::tab:related_work",
      "2608.25992::tab:ablation_predictor"
    ],
    "unknown_citations": [],
    "diagnostics": [
      {
        "line": 6,
        "claim": "WizardLM-13b**:",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "13"
        ],
        "ungrounded_tokens": [
          "b",
          "wizardlm"
        ]
      },
      {
        "line": 7,
        "claim": "Epochs: 3.0 and 2.50",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "2.5",
          "3"
        ],
        "ungrounded_tokens": [
          "epochs"
        ]
      },
      {
        "line": 8,
        "claim": "Performance metrics across various datasets:",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_tokens"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": [
          "across",
          "datasets",
          "metrics",
          "performance",
          "various"
        ]
      },
      {
        "line": 9,
        "claim": "MMLU: 52.92 and 52.50",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "52.5",
          "52.92"
        ],
        "ungrounded_tokens": [
          "mmlu"
        ]
      },
      {
        "line": 10,
        "claim": "ARC: 57.25 and 56.83",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "56.83",
          "57.25"
        ],
        "ungrounded_tokens": [
          "arc"
        ]
      },
      {
        "line": 11,
        "claim": "HellaSwag: 80.88 and 78.63",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "78.63",
          "80.88"
        ],
        "ungrounded_tokens": [
          "hellaswag"
        ]
      },
      {
        "line": 12,
        "claim": "TruthfulQA: 50.55 and 49.72",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "49.72",
          "50.55"
        ],
        "ungrounded_tokens": [
          "truthfulqa"
        ]
      },
      {
        "line": 13,
        "claim": "HumanEval: 24.0 and 22.8",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "22.8",
          "24"
        ],
        "ungrounded_tokens": [
          "humaneval"
        ]
      },
      {
        "line": 14,
        "claim": "GSM8k: 37.15 and 35.81",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "35.81",
          "37.15"
        ],
        "ungrounded_tokens": [
          "gsm",
          "k"
        ]
      },
      {
        "line": 15,
        "claim": "AlpacaEval: 75.31 and 74.09",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "74.09",
          "75.31"
        ],
        "ungrounded_tokens": [
          "alpacaeval"
        ]
      },
      {
        "line": 16,
        "claim": "MT-Bench: 6.35 and 6.27",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "6.27",
          "6.35"
        ],
        "ungrounded_tokens": [
          "bench",
          "mt"
        ]
      },
      {
        "line": 17,
        "claim": "WizardEval: 89.1 and 88.2",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "88.2",
          "89.1"
        ],
        "ungrounded_tokens": [
          "wizardeval"
        ]
      },
      {
        "line": 18,
        "claim": "",
        "citations": [
          "2304.12244::tab:ablatio_ckpt"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 20,
        "claim": "WizardLM-70b**:",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "7E+1"
        ],
        "ungrounded_tokens": [
          "b",
          "wizardlm"
        ]
      },
      {
        "line": 21,
        "claim": "Epochs: 3.0 and 2.75",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "2.75",
          "3"
        ],
        "ungrounded_tokens": [
          "epochs"
        ]
      },
      {
        "line": 22,
        "claim": "Performance metrics across various datasets:",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_tokens"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": [
          "across",
          "datasets",
          "metrics",
          "performance",
          "various"
        ]
      },
      {
        "line": 23,
        "claim": "MMLU: 63.32 and 63.44",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "63.32",
          "63.44"
        ],
        "ungrounded_tokens": [
          "mmlu"
        ]
      },
      {
        "line": 24,
        "claim": "ARC: 64.52 and 64.89",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "64.52",
          "64.89"
        ],
        "ungrounded_tokens": [
          "arc"
        ]
      },
      {
        "line": 25,
        "claim": "HellaSwag: 83.21 and 84.06",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "83.21",
          "84.06"
        ],
        "ungrounded_tokens": [
          "hellaswag"
        ]
      },
      {
        "line": 26,
        "claim": "TruthfulQA: 54.60 and 53.21",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "53.21",
          "54.6"
        ],
        "ungrounded_tokens": [
          "truthfulqa"
        ]
      },
      {
        "line": 27,
        "claim": "HumanEval: 42.1 and 42.4",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "42.1",
          "42.4"
        ],
        "ungrounded_tokens": [
          "humaneval"
        ]
      },
      {
        "line": 28,
        "claim": "GSM8k: 70.61 and 69.55",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "69.55",
          "70.61"
        ],
        "ungrounded_tokens": [
          "gsm",
          "k"
        ]
      },
      {
        "line": 29,
        "claim": "AlpacaEval: 89.32 and 89.09",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "89.09",
          "89.32"
        ],
        "ungrounded_tokens": [
          "alpacaeval"
        ]
      },
      {
        "line": 30,
        "claim": "MT-Bench: 7.46 and 7.38",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "7.38",
          "7.46"
        ],
        "ungrounded_tokens": [
          "bench",
          "mt"
        ]
      },
      {
        "line": 31,
        "claim": "WizardEval: 99.7 and 99.3",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "99.3",
          "99.7"
        ],
        "ungrounded_tokens": [
          "wizardeval"
        ]
      },
      {
        "line": 32,
        "claim": "",
        "citations": [
          "2304.12244::tab:ablatio_ckpt"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 35,
        "claim": "Offline-IPO** with different $\\eta$ values:",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_tokens"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": [
          "different",
          "eta",
          "ipo",
          "offline"
        ]
      },
      {
        "line": 36,
        "claim": "$\\eta = 0.1$: 0.879, 0.5, 0.673, 0.769, 9.36",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.1",
          "0.5",
          "0.673",
          "0.769",
          "0.879",
          "9.36"
        ],
        "ungrounded_tokens": [
          "eta"
        ]
      },
      {
        "line": 37,
        "claim": "$\\eta = 1.0$: 0.710, 0.230, 0.328, 0.5, 6.55",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.23",
          "0.328",
          "0.5",
          "0.71",
          "1",
          "6.55"
        ],
        "ungrounded_tokens": [
          "eta"
        ]
      },
      {
        "line": 38,
        "claim": "",
        "citations": [
          "2402.07314::tab:ipo_search"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 40,
        "claim": "SFT**: 0.5, 0.121, 0.205, 0.231, 4.63",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.121",
          "0.205",
          "0.231",
          "0.5",
          "4.63"
        ],
        "ungrounded_tokens": [
          "sft"
        ]
      },
      {
        "line": 41,
        "claim": "",
        "citations": [
          "2402.07314::tab:ipo_search"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 44,
        "claim": "GLEMGNN**: 66.10, 81.72, {76.43}",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "66.1",
          "76.43",
          "81.72"
        ],
        "ungrounded_tokens": [
          "glemgnn"
        ]
      },
      {
        "line": 45,
        "claim": "InstructGLM**: 57.94, 71.26, 39.09",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "39.09",
          "57.94",
          "71.26"
        ],
        "ungrounded_tokens": [
          "instructglm"
        ]
      },
      {
        "line": 46,
        "claim": "LLaGA**: 62.94, 52.46, 72.78",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "52.46",
          "62.94",
          "72.78"
        ],
        "ungrounded_tokens": [
          "llaga"
        ]
      },
      {
        "line": 47,
        "claim": "GraphAdapter**: {67.40}, 72.75, 74.45",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "67.4",
          "72.75",
          "74.45"
        ],
        "ungrounded_tokens": [
          "graphadapter"
        ]
      },
      {
        "line": 48,
        "claim": "",
        "citations": [
          "2410.12096::tab:TAGs"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 51,
        "claim": "Search-R1 with mask**: 0.480, 0.638, 0.457, 0.433, 0.382, 0.196, 0.432, 0.431",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.196",
          "0.382",
          "0.431",
          "0.432",
          "0.433",
          "0.457",
          "0.48",
          "0.638"
        ],
        "ungrounded_tokens": [
          "mask",
          "r",
          "search"
        ]
      },
      {
        "line": 52,
        "claim": "Search-R1 without mask**: 0.388, 0.567, 0.391, 0.325, 0.321, 0.108, 0.304, 0.343",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.108",
          "0.304",
          "0.321",
          "0.325",
          "0.343",
          "0.388",
          "0.391",
          "0.567"
        ],
        "ungrounded_tokens": [
          "mask",
          "r",
          "search",
          "without"
        ]
      },
      {
        "line": 53,
        "claim": "",
        "citations": [
          "2503.09516::tab:loss-mask"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 56,
        "claim": "Public+{\\\\textnormal{\\\\protect $\\\\overline{\\\\mathrlap{\\\\texttt{HQ}}\\\\phantom{\\\\texttt{QQ}}}$}}{\\\\textnormal{\\\\protect $\\\\overline{\\\\mathrlap{\\\\texttt{VL}}\\\\phantom{\\\\texttt{QQ}}}$}}**:",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_tokens"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": [
          "hq",
          "mathrlap",
          "overline",
          "phantom",
          "protect",
          "public",
          "qq",
          "textnormal",
          "texttt",
          "vl"
        ]
      },
      {
        "line": 57,
        "claim": "GPT4 Reason-query: 43.6, 42.9, 32.7, 38.8, 20.9, 25.8, 27.5, 31.5, 19.6, 7.4, 33.1, 35.7, 29.9",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "19.6",
          "20.9",
          "25.8",
          "27.5",
          "29.9",
          "31.5",
          "32.7",
          "33.1",
          "35.7",
          "38.8",
          "42.9",
          "43.6",
          "7.4"
        ],
        "ungrounded_tokens": [
          "gpt",
          "query",
          "reason"
        ]
      },
      {
        "line": 58,
        "claim": "Llama3.1-8B: original query: 12.5, 6.5, 7.7, 7.7, 3.9, 7.5, 8.6, 22.0, 17.1, 10.5, 7.4, 2.0, 9.5",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "10.5",
          "12.5",
          "17.1",
          "2",
          "22",
          "3.9",
          "6.5",
          "7.4",
          "7.5",
          "7.7",
          "8",
          "8.6",
          "9.5"
        ],
        "ungrounded_tokens": [
          "b",
          "llama",
          "original",
          "query"
        ]
      },
      {
        "line": 59,
        "claim": "Public+{\\\\textnormal{\\\\protect $\\\\overline{\\\\mathrlap{\\\\texttt{VL}}\\\\phantom{\\\\texttt{QQ}}}$}}: GPT4 Reason-query: 33.8, 41.3, 28.9, 40.2, 20.6, 24.2, 25.9, 34.7, 19.6, 4.8, 32.5, 29.2, 28.0",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "19.6",
          "20.6",
          "24.2",
          "25.9",
          "28",
          "28.9",
          "29.2",
          "32.5",
          "33.8",
          "34.7",
          "4.8",
          "40.2",
          "41.3"
        ],
        "ungrounded_tokens": [
          "gpt",
          "mathrlap",
          "overline",
          "phantom",
          "protect",
          "public",
          "qq",
          "query",
          "reason",
          "textnormal",
          "texttt",
          "vl"
        ]
      },
      {
        "line": 60,
        "claim": "Public+{\\\\textnormal{\\\\protect $\\\\overline{\\\\mathrlap{\\\\texttt{EQ}}\\\\phantom{\\\\texttt{QQ}}}$}}{\\\\textnormal{\\\\protect $\\\\overline{\\\\mathrlap{\\\\texttt{VL}}\\\\phantom{\\\\texttt{QQ}}}$}}: GPT4 Reason-query: 37.9, 42.1, 30.6, 40.0, 22.1, 25.6, 27.4, 31.8, 15.5, 6.1, 27.3, 28.7, 27.9",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "15.5",
          "22.1",
          "25.6",
          "27.3",
          "27.4",
          "27.9",
          "28.7",
          "30.6",
          "31.8",
          "37.9",
          "42.1",
          "4E+1",
          "6.1"
        ],
        "ungrounded_tokens": [
          "eq",
          "gpt",
          "mathrlap",
          "overline",
          "phantom",
          "protect",
          "public",
          "qq",
          "query",
          "reason",
          "textnormal",
          "texttt",
          "vl"
        ]
      },
      {
        "line": 61,
        "claim": "",
        "citations": [
          "2504.20595::tab:abl_data"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 64,
        "claim": "Router-R1-Qwen**: 0.388, 0.706, 0.384, 0.352, 0.434, 0.138, 0.512, 0.416",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.138",
          "0.352",
          "0.384",
          "0.388",
          "0.416",
          "0.434",
          "0.512",
          "0.706"
        ],
        "ungrounded_tokens": [
          "qwen",
          "r",
          "router"
        ]
      },
      {
        "line": 65,
        "claim": "FrugalGPT**: 0.265, 0.562, 0.362, 0.234, 0.268, 0.103, 0.430, 0.318",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.103",
          "0.234",
          "0.265",
          "0.268",
          "0.318",
          "0.362",
          "0.43",
          "0.562"
        ],
        "ungrounded_tokens": [
          "frugalgpt"
        ]
      },
      {
        "line": 66,
        "claim": "",
        "citations": [
          "2506.09033::tab:exp_more_exp"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 69,
        "claim": "Structured path only**: MAE: 0.0967, $\\Delta$ MAE: +0.0247",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.0247",
          "0.0967"
        ],
        "ungrounded_tokens": [
          "delta",
          "mae",
          "only",
          "path",
          "structured"
        ]
      },
      {
        "line": 70,
        "claim": "Dual paths + meta-learner**: MAE: 0.0720, $\\Delta$ MAE: 0",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0",
          "0.072"
        ],
        "ungrounded_tokens": [
          "delta",
          "dual",
          "learner",
          "mae",
          "meta",
          "paths"
        ]
      },
      {
        "line": 71,
        "claim": "Semantic path only**: MAE: 0.0788, $\\Delta$ MAE: +0.0068",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.0068",
          "0.0788"
        ],
        "ungrounded_tokens": [
          "delta",
          "mae",
          "only",
          "path",
          "semantic"
        ]
      },
      {
        "line": 72,
        "claim": "Dual paths, mean-combined**: MAE: 0.0843, $\\Delta$ MAE: +0.0123",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "0.0123",
          "0.0843"
        ],
        "ungrounded_tokens": [
          "combined",
          "delta",
          "dual",
          "mae",
          "mean",
          "paths"
        ]
      },
      {
        "line": 73,
        "claim": "",
        "citations": [
          "2608.25992::tab:ablation_predictor"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 76,
        "claim": "Alignment Methods: PPO \\citep{schulman2017proximal}",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_tokens"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": [
          "alignment",
          "citep",
          "methods",
          "ppo",
          "proximal",
          "schulman"
        ]
      },
      {
        "line": 77,
        "claim": "Multi-objective Rewards: \\ding{55}",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "55"
        ],
        "ungrounded_tokens": [
          "ding",
          "multi",
          "objective",
          "rewards"
        ]
      },
      {
        "line": 78,
        "claim": "Preference Arithmetic: \\ding{55}",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "55"
        ],
        "ungrounded_tokens": [
          "arithmetic",
          "ding",
          "preference"
        ]
      },
      {
        "line": 79,
        "claim": "Single Model: \\ding{51}",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "51"
        ],
        "ungrounded_tokens": [
          "ding",
          "model",
          "single"
        ]
      },
      {
        "line": 80,
        "claim": "Feasibility Guarantee: \\ding{51}",
        "citations": [],
        "passed": false,
        "errors": [
          "missing_citation",
          "ungrounded_number",
          "ungrounded_tokens",
          "ungrounded_numeric_context"
        ],
        "unknown_citations": [],
        "ungrounded_numbers": [
          "51"
        ],
        "ungrounded_tokens": [
          "ding",
          "feasibility",
          "guarantee"
        ]
      },
      {
        "line": 81,
        "claim": "",
        "citations": [
          "2402.18571::tab:comp"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      },
      {
        "line": 84,
        "claim": "",
        "citations": [
          "2608.14575::tab:related_work"
        ],
        "passed": true,
        "errors": [],
        "unknown_citations": [],
        "ungrounded_numbers": [],
        "ungrounded_tokens": []
      }
    ],
    "limitations": "Lexical and numeric grounding only; no semantic entailment or derived arithmetic is certified.",
    "missing_papers": []
  }
}
```

The generated text must also be inspected for comparative prose: the automated verifier is a lexical grounding check and does not independently establish scientific entailment. Full artifacts: [survey markdown](survey_v2/demo_survey.md), [verification](survey_v2/demo_verification.json), [evidence and traces](survey_v2/demo_evidence_cards.json).

## Key findings

**Clean init:** Ours SciRoute v2 accuracy is 0.6522; versus b4_matched_clean, accuracy difference 0.0435 [0.0000, 0.0972], latency difference 0.2354 [0.0675, 0.4103] seconds, and token difference 143.7971 [-24.5517, 308.0984]; versus b5_clean, accuracy difference -0.0145 [-0.0548, 0.0345], latency difference -1.5877 [-2.2473, -0.9997] seconds, and token difference -2022.1884 [-2931.5345, -1176.4906].

**Exploratory init:** Ours SciRoute v2 accuracy is 0.6232; versus b4_matched_exploratory, accuracy difference -0.0145 [-0.0615, 0.0317], latency difference -0.5519 [-0.9941, -0.2589] seconds, and token difference -354.5942 [-694.2308, -93.1867]; versus b5_exploratory, accuracy difference -0.0290 [-0.0597, 0.0000], latency difference -2.2313 [-2.8649, -1.6553] seconds, and token difference -2553.8551 [-3046.3279, -2105.4000].

**Baseline strength:** B1_fulltext obtains 0.9474 dual-visual accuracy with 0.0000 VLM calls/question. B3 obtains 0.8235 on the vision encoding controls with 1.0000 calls/question. Routing conclusions must therefore separate flat full-text access, explicit visual controls, and the broader SciRoute mixture. Vision encoding controls are not a broad measure of research reasoning.

**Edges ablation:** Clean Ours scores 0.6522 versus 0.5797 without structural edges (descriptive accuracy difference +0.0725); the same checkpoint and server were used.

**OOD limits:** The highest leak-free PaperScope recall in the observed matrix is 0.1388 (b3). This title-only retrieval setting remains difficult. M3SciQA open-answer F1 and exact-match accuracy use different denominators and should not be interpreted as one accuracy scale.

**Survey outcome:** Live transport and context budgeting succeeded, but the generated survey failed verification and manual comparative-prose inspection. No deterministic or local fallback replaced it. Missing inline citation failures do not by themselves prove that the transcribed numerical values are false.


## Integrity, cleanup, and reproducibility

`final_integrity.json`:
```json
{
  "checks": {
    "frozen": {
      "\u591a\u6a21\u6001\u79d1\u7814\u6587\u732e\u7efc\u8ff0Agent.pdf": true,
      "configs/reward_b4_uniform.yaml": true,
      "data/processed/sciroute_test.jsonl": true,
      "data/processed/sciroute_graph.json": true,
      "data/processed/ood_m3sciqa_test.jsonl": true,
      "data/processed/ood_m3sciqa_graph.json": true,
      "data/processed/ood_paperscope_test.jsonl": true,
      "data/processed/ood_paperscope_graph.json": true
    },
    "existing_eval_results": {
      "results/eval_b2_k2.json": true,
      "results/eval_b1.json": true,
      "results/eval_ours_grpo_exploratory.json": true,
      "results/eval_b2_k3.json": true,
      "results/eval_ours_g15_exploratory.json": true,
      "results/eval_ours_no_edges.json": true,
      "results/eval_b4_matched_exploratory.json": true,
      "results/eval_ours_grpo_clean.json": true,
      "results/eval_b3.json": true,
      "results/eval_b4_matched_clean.json": true,
      "results/eval_ours_no_edges_clean.json": true,
      "results/eval_b4_grpo.json": true,
      "results/eval_ours_g12.json": true,
      "results/eval_ours_grpo.json": true,
      "results/eval_b2_k1.json": true,
      "results/eval_b5_clean.json": true,
      "results/eval_b3_p3.json": true,
      "results/eval_b5_sft.json": true,
      "results/eval_b5_exploratory.json": true
    }
  },
  "port_24535_free": true,
  "gpu2_process_rows": [],
  "gpu2_utilization_percent": 0,
  "evaluation_matrix": {
    "b1": {
      "checkpoint_path": "/workspace/.cache/modelscope/qwen2.5-7b-instruct",
      "method": "b1",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "b1_fulltext": {
      "checkpoint_path": "/workspace/.cache/modelscope/qwen2.5-7b-instruct",
      "method": "b1_fulltext",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "b3": {
      "checkpoint_path": "/workspace/.cache/modelscope/qwen2.5-7b-instruct",
      "method": "b3",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "b5_clean": {
      "checkpoint_path": "/workspace/checkpoints/qwen2.5-7b-sft-clean-p3-merged",
      "method": "b5_clean",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "b4_matched_clean": {
      "checkpoint_path": "/workspace/checkpoints/qwen2.5-7b-grpo-b4-matched-clean-merged",
      "method": "b4_matched",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "ours_grpo_clean": {
      "checkpoint_path": "/workspace/checkpoints/qwen2.5-7b-grpo-ours-clean-merged",
      "method": "ours_grpo",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "ours_no_edges_clean": {
      "checkpoint_path": "/workspace/checkpoints/qwen2.5-7b-grpo-ours-clean-merged",
      "method": "ours_no_edges",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "b5_exploratory": {
      "checkpoint_path": "/workspace/checkpoints/qwen2.5-7b-sft-exp-p3-merged",
      "method": "b5_exploratory",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "b4_matched_exploratory": {
      "checkpoint_path": "/workspace/checkpoints/qwen2.5-7b-grpo-b4-matched-exploratory-merged",
      "method": "b4_matched",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "ours_grpo_exploratory": {
      "checkpoint_path": "/workspace/checkpoints/qwen2.5-7b-grpo-ours-exploratory-merged",
      "method": "ours_grpo",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    },
    "ours_g15_exploratory": {
      "checkpoint_path": "/workspace/checkpoints/qwen2.5-7b-grpo-ours-g15-exploratory-merged",
      "method": "ours_g15",
      "counts": {
        "sciroute_v2": 69,
        "sciroute_dual_visual_v2": 19,
        "sciroute_vision_mandatory_v2": 17,
        "m3sciqa": 50,
        "paperscope_v2": 40
      },
      "max_turns": 7,
      "workers": 4,
      "dataset_hashes_match": true
    }
  },
  "server_lifecycle": {
    "server_start": 8,
    "server_stop": 8,
    "server_ready": 8,
    "port_free_before_start": 8,
    "port_free_after_stop": 8
  },
  "survey_live_command_verified": true,
  "survey_live_http_200": true,
  "survey_verification_passed": false,
  "survey_stage2_usage": {
    "prompt_tokens": 2166,
    "total_tokens": 4113,
    "completion_tokens": 1947,
    "prompt_tokens_details": null,
    "completion_tokens_details": null
  }
}
```

`dataset_audit.json`:
```json
{
  "paperscope_corpus_only_rebuild_equal": true,
  "paperscope_corpus_papers": 500,
  "paperscope_questions_equal_frozen": true,
  "datasets": {
    "sciroute_test_v2.jsonl": {
      "sha256": "c2f7555e591372694b75f4f209e7a185894b240f840386c3a02864d67466401e",
      "samples": 69
    },
    "sciroute_test_dual_visual_v2.jsonl": {
      "sha256": "8798ad8ad4e797da8658497433e78e1af29e6374311613abaccb9cd2861ef336",
      "samples": 19
    },
    "sciroute_test_vision_mandatory_v2.jsonl": {
      "sha256": "0abed3883a909515b45c870131b777d415eacdb449a1ba6d280ffaa4f094b436",
      "samples": 17
    },
    "ood_m3sciqa_test.jsonl": {
      "sha256": "f3f0c1edd5af3fbfdff8da0acb02d6e23f60b0d5a390f8accb2fcca2a3399b69",
      "samples": 50
    },
    "ood_paperscope_test_v2.jsonl": {
      "sha256": "e9fec8fe6421958bb7d126a9ca4bb783c660e10ef8eeddce4aad750ad8ccca60",
      "samples": 40
    }
  }
}
```

Final GPU 2 state:
```text
mx-smi  version: 2.3.1

=================== MetaX System Management Interface Log ===================
Timestamp                                         : Sun Dec  6 13:04:30 2026

Attached GPUs                                     : 8
+---------------------------------------------------------------------------------+
| MX-SMI 2.3.1                       Kernel Mode Driver Version: 3.8.1            |
| MACA Version: 3.7.1.5              BIOS Version: 1.29.1.0                       |
|------------------+-----------------+---------------------+----------------------|
| Board       Name | GPU   Persist-M | Bus-id              | GPU-Util      sGPU-M |
| Pwr:Usage/Cap    | Temp       Perf | Memory-Usage        | GPU-State            |
|==================+=================+=====================+======================|
| 2     MetaX C550 | 2           Off | 0000:4d:00.0        | 0%          Disabled |
| 95W / 450W       | 36C          P0 | 858/65536 MiB       | Available            |
+------------------+-----------------+---------------------+----------------------+

+---------------------------------------------------------------------------------+
| Process:                                                                        |
|  GPU                    PID         Process Name                 GPU Memory     |
|                                                                  Usage(MiB)     |
|=================================================================================|
|  no process found                                                               |
+---------------------------------------------------------------------------------+

End of Log

```

Execution commands and lifecycle checks are recorded in [execution_events.jsonl](execution_events.jsonl). Per-model vLLM logs, per-method logs, and HTTP audit JSONL files are in the same directory. The orchestration and audit wrappers do not modify the evaluation harness or survey implementation. An inherited orphan engine on GPU 2 (engine PID 333326, worker PID 333936, no API listener, CUDA_VISIBLE_DEVICES=2) was terminated before starting; evidence is in preexisting_gpu2_orphan.json.

The outer execution wrapper reached its 3,600-second timeout while the original container orchestrator (PID 850161) continued. That existing process was monitored without being killed or restarted; no completed benchmark was rerun. The lifecycle log establishes the actual checkpoint sequence.

A final SHA-256 manifest for new evaluation, survey, summary, audit, and orchestration artifacts is [final_outputs_sha256.json](final_outputs_sha256.json). Runtime cache and bytecode files are excluded.

Reproduce summary only: `python3 results/v2/build_summary.py`. Re-run read-only integrity and dataset audits inside the container: `sg docker -c 'docker exec -e CUDA_VISIBLE_DEVICES=2 scigraph-rl-train bash /workspace/results/v2/verify_step2a.sh'`. Full verification output is in [final_verification.log](final_verification.log).
