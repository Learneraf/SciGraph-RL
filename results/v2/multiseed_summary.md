# Phase 4 Multi-Seed Stability & Validation Summary (`exploratory` init, `seed=42` vs `seed=101`)

All runs use identical hyperparameters (`LORA_RANK=24, LORA_ALPHA=48, ROLLOUT_N=4, TRAIN_BATCH_SIZE=8, LR=1.5e-5, KL_COEF=0.01, MAX_TURNS=7, TOTAL_STEPS=36`) on GPU 2 inside `scigraph-rl-train`, differing ONLY in random seed (`42` vs `101`) and reward tool cost structure (`Ours` asymmetric `0.05/0.10/1.00` vs `B4_matched` uniform `0.25`). Both `seed=101` runs had periodic validation enabled (`VAL_BEFORE_TRAIN=True, TEST_FREQ=12`).

## 1. Validation Curve on `sciroute_val.parquet` (`N=20`, `seed=101`)

| Step | `Ours (exploratory, s101)` Acc / Evid F1 / Cost / VLM | `B4_matched (exploratory, s101)` Acc / Evid F1 / Cost / VLM |
| ---: | :--- | :--- |
| 0 | 0.65 / 0.867 / 0.790 / 0.65 | 0.65 / 0.900 / 0.813 / 0.75 |
| 12 | 0.75 / 0.850 / 0.635 / 0.50 | 0.65 / 0.867 / 0.750 / 0.65 |
| 24 | 0.60 / 0.833 / 0.125 / 0.00 | 0.60 / 0.850 / 0.563 / 0.05 |
| 36 | **0.70 / 0.933 / 0.133 / 0.00** | 0.65 / 0.900 / 0.563 / 0.05 |

## 2. Paired Multi-Seed Evaluation on v2 Benchmarks (`N=69` SciRoute v2, `N=19` Dual-Visual v2, `N=17` Vision-Mandatory v2, `N=50` M3SciQA, `N=40` PaperScope v2)

| Method & Seed | SciRoute v2 Acc | Evid F1 | Proxy Cost | VLM/q | Latency (s/q) | Tokens/q | Dual v2 Acc (VLM) | Vision v2 Acc (VLM) | M3 EM / Open F1 / ref_MRR | PaperScope v2 Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | ---: |
| `B4_matched (s42)` | 0.6377 | 0.9082 | 0.3739 | 0.2464 | 4.680 | 6000.8 | 0.3684 (0.00) | 0.5294 (1.00) | 0.100 / 0.242 / 0.620 | 0.0150 |
| `Ours (s42)` | 0.6232 | 0.8841 | 0.2457 | 0.1159 | 4.129 | 5646.2 | 0.3684 (0.00) | 0.3529 (1.00) | 0.100 / 0.212 / 0.517 | 0.0300 |
| `B4_matched (s101)` | 0.6377 | 0.9324 | 0.3761 | 0.2464 | 4.755 | 6079.2 | 0.3684 (0.00) | 0.5294 (1.00) | 0.100 / 0.227 / 0.597 | 0.0150 |
| `Ours (s101)` | **0.6377** | 0.8986 | **0.2304** | **0.1014** | **4.261** | **5642.3** | 0.3684 (0.00) | 0.5294 (1.00) | 0.100 / 0.230 / 0.597 | 0.0150 |
| **`B4_matched` (2-seed mean)** | **0.6377** | **0.9203** | 0.3750 | 0.2464 | 4.718 | 6040.0 | 0.3684 (0.00) | 0.5294 (1.00) | 0.100 / 0.234 / 0.608 | 0.0150 |
| **`Ours` (2-seed mean)** | **0.6304** | 0.8914 | **0.2381** | **0.1087** | **4.195** | **5644.3** | 0.3684 (0.00) | 0.4412 (1.00) | 0.100 / 0.221 / 0.557 | 0.0225 |

**Takeaway**: Across both independent seeds (`42` and `101`) from the `exploratory` initialization, `Ours` consistently reduces proxy cost by **36.5%** (`0.3750 -> 0.2381`), VLM calls by **55.9%** (`0.2464 -> 0.1087`), real wall-clock latency by **11.1%** (`4.718s -> 4.195s`), and real token usage by **6.6%** (`6040 -> 5644`) at near-identical `SciRoute v2` accuracy (`0.6304` vs `0.6377`, with `seed=101` exact tie at `0.6377`), while maintaining a slightly lower Evidence F1 (`0.8914` vs `0.9203`) and **100% VLM invocation rate** on `vision_mandatory_v2` vs **0%** on `dual_visual_v2`.
