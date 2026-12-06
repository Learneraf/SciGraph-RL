| WizardLM-13b | Epoch | Avg. | MMLU | ARC | HellaSwag | TruthfulQA | HumanEval | GSM8k | AlpacaEval | MT-Bench | WizardEval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.0 | 58.96 | 52.92 | 57.25 | 80.88 | 50.55 | 24.0 | 37.15 | 75.31 | 6.35 | 89.1 |
| 2.50 | 57.92 | 52.50 | 56.83 | 78.63 | 49.72 | 22.8 | 35.81 | 74.09 | 6.27 | 88.2 |

| WizardLM-70b | Epoch | Avg. | MMLU | ARC | HellaSwag | TruthfulQA | HumanEval | GSM8k | AlpacaEval | MT-Bench | WizardEval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.0 | 71.33 | 63.32 | 64.52 | 83.21 | 54.60 | 42.1 | 70.61 | 89.32 | 7.46 | 99.7 |
| 2.75 | 71.08 | 63.44 | 64.89 | 84.06 | 53.21 | 42.4 | 69.55 | 89.09 | 7.38 | 99.3 |

Offline-IPO-$\eta=0.1$ outperforms Offline-IPO-$\eta=1.0$ in terms of AlpacaEval2 score with 9.36 compared to 6.55.

GLEMGNN achieves higher scores than InstructGLM and LLaGA across all datasets, with GLEMGNN scoring 66.10 on Instagram, 81.72 on Pubmed, and 76.43 on ogbn-arxiv.

Search-R1 with masking performs better than Search-R1 without masking for all datasets except Musique, with an average improvement of 0.098.

Public+{\\textnormal{\\protect $\\overline{\\mathrlap{\\texttt{HQ}}\\phantom{\\texttt{QQ}}}$}}{\\textnormal{\\protect $\\overline{\\mathrlap{\\texttt{VL}}\\phantom{\\texttt{QQ}}}$}} shows significant improvements over Llama3.1-8B in various query types, especially in Bio., Earth., Econ., and TheoQ., with scores ranging from 32.7 to 43.6.

Router-R1-Qwen and FrugalGPT demonstrate varying performance in General QA and Multi-Hop QA tasks, with Router-R1-Qwen achieving higher scores in most categories.

The structured path variant of the predictor has the highest MAE at 0.0967, while the dual paths combined variant has the lowest at 0.0720.