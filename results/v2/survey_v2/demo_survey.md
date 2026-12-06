## Comparative Survey of Academic Research Methods, Results, and Limitations

### Comparison of Methods, Results, and Limitations

#### WizardLM Models
- **WizardLM-13b**:
  - Epochs: 3.0 and 2.50
  - Performance metrics across various datasets:
    - MMLU: 52.92 and 52.50
    - ARC: 57.25 and 56.83
    - HellaSwag: 80.88 and 78.63
    - TruthfulQA: 50.55 and 49.72
    - HumanEval: 24.0 and 22.8
    - GSM8k: 37.15 and 35.81
    - AlpacaEval: 75.31 and 74.09
    - MT-Bench: 6.35 and 6.27
    - WizardEval: 89.1 and 88.2
  - [2304.12244::tab:ablatio_ckpt]

- **WizardLM-70b**:
  - Epochs: 3.0 and 2.75
  - Performance metrics across various datasets:
    - MMLU: 63.32 and 63.44
    - ARC: 64.52 and 64.89
    - HellaSwag: 83.21 and 84.06
    - TruthfulQA: 54.60 and 53.21
    - HumanEval: 42.1 and 42.4
    - GSM8k: 70.61 and 69.55
    - AlpacaEval: 89.32 and 89.09
    - MT-Bench: 7.46 and 7.38
    - WizardEval: 99.7 and 99.3
  - [2304.12244::tab:ablatio_ckpt]

#### Offline-IPO and SFT Methods
- **Offline-IPO** with different $\eta$ values:
  - $\eta = 0.1$: 0.879, 0.5, 0.673, 0.769, 9.36
  - $\eta = 1.0$: 0.710, 0.230, 0.328, 0.5, 6.55
  - [2402.07314::tab:ipo_search]
  
- **SFT**: 0.5, 0.121, 0.205, 0.231, 4.63
  - [2402.07314::tab:ipo_search]

#### TAGs (Text Adaptation for Graphs)
- **GLEMGNN**: 66.10, 81.72, {76.43}
- **InstructGLM**: 57.94, 71.26, 39.09
- **LLaGA**: 62.94, 52.46, 72.78
- **GraphAdapter**: {67.40}, 72.75, 74.45
  - [2410.12096::tab:TAGs]

#### Loss Masking
- **Search-R1 with mask**: 0.480, 0.638, 0.457, 0.433, 0.382, 0.196, 0.432, 0.431
- **Search-R1 without mask**: 0.388, 0.567, 0.391, 0.325, 0.321, 0.108, 0.304, 0.343
  - [2503.09516::tab:loss-mask]

#### Ablation Study on Data
- **Public+{\\textnormal{\\protect $\\overline{\\mathrlap{\\texttt{HQ}}\\phantom{\\texttt{QQ}}}$}}{\\textnormal{\\protect $\\overline{\\mathrlap{\\texttt{VL}}\\phantom{\\texttt{QQ}}}$}}**:
  - GPT4 Reason-query: 43.6, 42.9, 32.7, 38.8, 20.9, 25.8, 27.5, 31.5, 19.6, 7.4, 33.1, 35.7, 29.9
  - Llama3.1-8B: original query: 12.5, 6.5, 7.7, 7.7, 3.9, 7.5, 8.6, 22.0, 17.1, 10.5, 7.4, 2.0, 9.5
  - Public+{\\textnormal{\\protect $\\overline{\\mathrlap{\\texttt{VL}}\\phantom{\\texttt{QQ}}}$}}: GPT4 Reason-query: 33.8, 41.3, 28.9, 40.2, 20.6, 24.2, 25.9, 34.7, 19.6, 4.8, 32.5, 29.2, 28.0
  - Public+{\\textnormal{\\protect $\\overline{\\mathrlap{\\texttt{EQ}}\\phantom{\\texttt{QQ}}}$}}{\\textnormal{\\protect $\\overline{\\mathrlap{\\texttt{VL}}\\phantom{\\texttt{QQ}}}$}}: GPT4 Reason-query: 37.9, 42.1, 30.6, 40.0, 22.1, 25.6, 27.4, 31.8, 15.5, 6.1, 27.3, 28.7, 27.9
  - [2504.20595::tab:abl_data]

#### Router-R1-Qwen and FrugalGPT
- **Router-R1-Qwen**: 0.388, 0.706, 0.384, 0.352, 0.434, 0.138, 0.512, 0.416
- **FrugalGPT**: 0.265, 0.562, 0.362, 0.234, 0.268, 0.103, 0.430, 0.318
  - [2506.09033::tab:exp_more_exp]

#### Ablation Predictor
- **Structured path only**: MAE: 0.0967, $\Delta$ MAE: +0.0247
- **Dual paths + meta-learner**: MAE: 0.0720, $\Delta$ MAE: 0
- **Semantic path only**: MAE: 0.0788, $\Delta$ MAE: +0.0068
- **Dual paths, mean-combined**: MAE: 0.0843, $\Delta$ MAE: +0.0123
  - [2608.25992::tab:ablation_predictor]

#### Alignment Methods and Feasibility Guarantees
- Alignment Methods: PPO \citep{schulman2017proximal}
- Multi-objective Rewards: \ding{55}
- Preference Arithmetic: \ding{55}
- Single Model: \ding{51}
- Feasibility Guarantee: \ding{51}
  - [2402.18571::tab:comp]

#### Key Differences Between HW-Router and Existing Routing Approaches
- [2608.14575::tab:related_work]