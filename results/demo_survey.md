# Grounded Multimodal Literature Survey

## Evidence comparison

| Reported evidence | Source |
| :--- | :--- |
| Model: WizardLM-13b; Epoch: 2.50; Avg.: 57.92; MMLU: 52.50; ARC: 56.83; HellaSwag: 78.63; TruthfulQA: 49.72; HumanEval: 22.8; GSM8k: 35.81; AlpacaEval: 74.09; MT-Bench: 6.27; WizardEval: 88.2 | [2304.12244::tab:ablatio_ckpt] |
| Models: SFT; v.s; SFT: $0.5$; v.s; $\eta=0.1$: 0.121; v.s; $\eta=0.5$: 0.205; v.s; $\eta=1.0$: 0.231; AlpacaEval2: 4.63 | [2402.07314::tab:ipo_search] |
| Alignment Methods: PPO \citep{schulman2017proximal}; Multi-objective Rewards: \ding{55}; Preference Arithmetic: \ding{55}; Single Model: \ding{51}; Feasibility Guarantee: \ding{51} | [2402.18571::tab:comp] |
| : GCN; {Instagram}: 63.79; {Pubmed}: 78.98; {ogbn-arxiv}: 71.82 | [2410.12096::tab:TAGs] |
| Method: \Ours w; mask; NQ: 0.480; TriviaQA: 0.638; PopQA: 0.457; HotpotQA: 0.433; 2wiki: 0.382; Musique: 0.196; Bamboogle: 0.432; Avg.: 0.431 | [2503.09516::tab:loss-mask] |
| : ; StackExchange: Bio.; : Earth.; : Econ.; : Psy.; : Rob.; : Stack.; : Sus.; Coding: Leet.; : Pony; Theorem-based: AoPS; : TheoQ.; : TheoT.; Avg.:  | [2504.20595::tab:abl_data] |
| \rowcolor{white} Methods: \rowcolor{white}; General QA: NQ$^\dagger$; : TriviaQA; : PopQA; Multi-Hop QA: HpQA$^\dagger$; : 2wiki; : Musique; : Bamb; : \makecell(c){Avg.} | [2506.09033::tab:exp_more_exp] |
| \makecell(l){Methods}: Modeling}; \makecell(c){Quality: \makecell(c){Cost; : ; : ; : ; :  | [2608.14575::tab:related_work] |
| Predictor Variant: Structured path only; MAE: 0.0967; $\Delta$ MAE: +0.0247 | [2608.25992::tab:ablation_predictor] |

## Paper findings

Table (tab:ablatio_ckpt) [2304.12244::tab:ablatio_ckpt]

Table (tab:ipo_search) [2402.07314::tab:ipo_search]

Table (tab:comp) [2402.18571::tab:comp]

Table (tab:TAGs) [2410.12096::tab:TAGs]

Table (tab:loss-mask) [2503.09516::tab:loss-mask]

Table (tab:abl_data) [2504.20595::tab:abl_data]

Table (tab:exp_more_exp) [2506.09033::tab:exp_more_exp]

Table (tab:related_work) [2608.14575::tab:related_work]

Table (tab:ablation_predictor) [2608.25992::tab:ablation_predictor]

