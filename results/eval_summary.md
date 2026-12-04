# SciGraph-RL Experimental Evaluation Summary

## 1. Main Comparison on `SciRoute-MMBench` Held-Out Test (N=69, 9 Unseen Papers)

| Method | Accuracy | Evid F1 | Table Acc | Fig Acc | Eq Acc | L2 Acc | Avg VLM Calls | Avg Cost | Avg Steps | Format OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1: Flat Text RAG | 0.015 | 0.012 | 0.000 | 0.042 | 0.000 | 0.000 | 0.00 | 0.050 | 1.00 | 1.000 |
| B2: Static Late-Fusion (k=1) | 0.261 | 0.432 | 0.464 | 0.083 | 0.273 | 0.000 | 1.00 | 1.100 | 2.00 | 1.000 |
| B2: Static Late-Fusion (k=2) | 0.232 | 0.406 | 0.357 | 0.125 | 0.273 | 0.000 | 2.00 | 2.100 | 3.00 | 1.000 |
| B2: Static Late-Fusion (k=3) | 0.246 | 0.422 | 0.464 | 0.042 | 0.273 | 0.000 | 3.00 | 3.100 | 4.00 | 1.000 |
| B3: Prompt ReAct Agent | 0.188 | 0.015 | 0.036 | 0.458 | 0.091 | 0.000 | 0.33 | 0.465 | 2.33 | 0.246 |
| B5: SFT-Only Graph Agent | 0.638 | 0.937 | 0.393 | 0.917 | 1.000 | 0.000 | 0.35 | 0.480 | 2.51 | 0.986 |
| B4: Uniform-Cost Graph RL | 0.652 | 0.952 | 0.393 | 0.958 | 1.000 | 0.000 | 0.35 | 0.480 | 2.51 | 0.986 |
| Ours: SciGraph-RL (gamma=0.5) | 0.638 | 0.937 | 0.393 | 0.917 | 1.000 | 0.000 | 0.35 | 0.480 | 2.51 | 0.986 |
| Ours: SciGraph-RL (gamma=1.2) | 0.638 | 0.937 | 0.393 | 0.917 | 1.000 | 0.000 | 0.35 | 0.480 | 2.51 | 0.986 |
| Ablation: Ours w/o Structural Edges | 0.609 | 0.749 | 0.393 | 0.875 | 0.909 | 0.000 | 0.35 | 0.480 | 2.51 | 0.986 |

## 2. Out-of-Domain Generalization on `M3SciQA` Validation Sample (N=50: 25 Table / 25 Figure)

| Method | Ans Acc | Token F1 | MRR | Recall@3 | Evid F1 | VLM (Table) | VLM (Figure) | Avg VLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1: Flat Text RAG | 0.292 | 0.318 | 0.831 | 0.420 | 0.387 | 0.00 | 0.00 | 0.00 |
| B2: Static Late-Fusion (k=2) | 0.182 | 0.186 | 0.954 | 0.640 | 0.207 | 2.00 | 2.00 | 2.00 |
| B3: Prompt ReAct Agent | 0.172 | 0.180 | 0.588 | 0.340 | 0.082 | 0.12 | 0.60 | 0.36 |
| B5: SFT-Only Graph Agent | 0.082 | 0.090 | 0.000 | 0.000 | 0.000 | 0.04 | 0.00 | 0.02 |
| B4: Uniform-Cost Graph RL | 0.083 | 0.090 | 0.000 | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 |
| Ours: SciGraph-RL (gamma=0.5) | 0.091 | 0.099 | 0.000 | 0.000 | 0.000 | 0.04 | 0.00 | 0.02 |

## 3. Out-of-Domain Generalization on `PaperScope` Corpus-1 Reasoning Sample (N=40, 4 Subtasks)

| Method | Paper Recall | Paper F1 | Token F1 | EM | Avg Steps | Avg VLM Calls | Avg Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1: Flat Text RAG | 0.046 | 0.040 | 0.037 | 0.000 | 1.00 | 0.00 | 0.050 |
| B3: Prompt ReAct Agent | 0.129 | 0.100 | 0.016 | 0.000 | 5.38 | 0.07 | 0.347 |
| B5: SFT-Only Graph Agent | 0.000 | 0.000 | 0.031 | 0.000 | 2.05 | 0.00 | 0.102 |
| B4: Uniform-Cost Graph RL | 0.000 | 0.000 | 0.031 | 0.000 | 2.02 | 0.00 | 0.101 |
| Ours: SciGraph-RL (gamma=0.5) | 0.000 | 0.000 | 0.031 | 0.000 | 1.98 | 0.00 | 0.099 |

## 4. GRPO Training Trajectory Summary

- **B4 Uniform-Cost GRPO** (`16` steps): initial reward `0.6950` -> final `0.6081`
- **Ours Cost-Asymmetric GRPO (`gamma=0.5`)** (`16` steps): initial reward `1.5618` -> final `1.2709`
- **Final Rollout Avg VLM Calls**: B4=`0.375` vs. Ours=`0.375`
