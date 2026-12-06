# Grounded Multimodal Literature Survey

## Evidence comparison

| Reported evidence | Source |
| :--- | :--- |
| Training large language models (LLMs) with open-domain instruction following data brings colossal success; However, manually creating such instruction data is very time-consuming and labor-intensive; Moreover, humans may struggle to produce high-complexity instructions; In this paper, we show an avenue for creating large amounts of instruction data with varying levels of complexity using LLM inste | [2304.12244::paper] |
| Model: ChatGPT-3.5; Avg.: 76.15; MMLU: 70.0; ARC: 85.2; HellaSwag: 85.5; TruthfulQA: 47.0; HumanEval: 48.1; GSM8k: 80.8; AlpacaEval: 89.37; MT-Bench: 7.94; WizardEval: 100.0 | [2304.12244::tab:all_models] |
| Model: WizardLM-13b; Avg.: 58.96; MMLU: 52.92; ARC: 57.25; HellaSwag: 80.88; TruthfulQA: 50.55; HumanEval: 24.0; GSM8k: 37.15; AlpacaEval: 75.31; MT-Bench: 6.35; WizardEval: 89.1 | [2304.12244::tab:ablatio] |
| : GPT-3.5; ShareGPT: 4.63; Alpaca: 3.00; C1: 5.48; C2: 6.35; C3: 6.84; C4: 7.08 | [2304.12244::tab:diff_lablers] |
| Model: WizardLM-13b; Epoch: 2.50; Avg.: 57.92; MMLU: 52.50; ARC: 56.83; HellaSwag: 78.63; TruthfulQA: 49.72; HumanEval: 22.8; GSM8k: 35.81; AlpacaEval: 74.09; MT-Bench: 6.27; WizardEval: 88.2 | [2304.12244::tab:ablatio_ckpt] |
| We investigate Reinforcement Learning from Human Feedback (RLHF) in the context of a general preference oracle; In particular, we do not assume the existence of a reward function and an oracle preference signal drawn from the Bradley-Terry model as most of the prior works do; We consider a standard mathematical formulation, the reverse-KL regularized minimax game between two LLMs for RLHF under ge | [2402.07314::paper] |
| Base Model: Gemma-2B-it; Method: BT; Chat: 95.0; Chat Hard: 40.8; Safety: 81.2; Reasoning: 74.2 | [2402.07314::tab:pref_and_bt] |
| Models: SFT; v.s; SFT: $0.5$; v.s; $\eta=0.1$: 0.121; v.s; $\eta=0.5$: 0.205; v.s; $\eta=1.0$: 0.231; AlpacaEval2: 4.63 | [2402.07314::tab:ipo_search] |
| Models: SFT; Settings: -; Gold WR v.s; IPO: 0.121; AlpacaEval2 WR: 4.63 | [2402.07314::full] |
| Notation: $\left\langle z_1,z_2\right\rangle$; Description: The inner product of two vectors $z_1^\top z_2$. | [2402.07314::tab:notation] |
| Fine-grained control over large language models (LLMs) remains a significant challenge, hindering their adaptability to diverse user needs; While Reinforcement Learning from Human Feedback (RLHF) shows promise in aligning LLMs, its reliance on scalar rewards often limits its ability to capture diverse user preferences in real-world applications; To address this limitation, we introduce the Directi | [2402.18571::paper] |
| Alignment Methods: PPO \citep{schulman2017proximal}; Multi-objective Rewards: \ding{55}; Preference Arithmetic: \ding{55}; Single Model: \ding{51}; Feasibility Guarantee: \ding{51} | [2402.18571::tab:comp] |
| For example, a generative model aligned by RLHF for helpfulness tends to produce verbose responses as shown in Figure \ref{fig:prompt-template} (Left) \citep{singhal2023long}, even though many users prefer answers that are both helpful and concise. | [2402.18571::fig:prompt-template] |
| \ref{fig:preference-conflict} (Left). | [2402.18571::fig:preference-conflict] |
| \end{enumerate} The whole procedure of our methods is summarized in Figure \ref{fig:DPA_procedure}. | [2402.18571::fig:DPA_procedure] |
| Graph representation learning, involving both node features and graph structures, is crucial for real-world applications but often encounters pervasive noise; State-of-the-art methods typically address noise by focusing separately on node features with large language models (LLMs) and on graph structures with graph structure learning models (GSLMs); In this paper, we introduce LangGSL, a robust fr | [2410.12096::paper] |
| : Edge Hom.; Cora: 0.81; Instagram: 0.10; Pubmed: 0.80; ogbn-arxiv: 0.65 | [2410.12096::tab:gslWStr] |
| : MLP; Pubmed: $73.00 \pm 0.30$; ogbn-arxiv: $55.21 \pm 0.11$; Instagram: $63.41 \pm 0.40$ | [2410.12096::tab:gslWOStr] |
| : GCN; {Instagram}: 63.79; {Pubmed}: 78.98; {ogbn-arxiv}: 71.82 | [2410.12096::tab:TAGs] |
| Backbone: ; : ; Instagram: Acc; : F1 | [2410.12096::tab:backbone] |
| Algorithm: General Settings; Hyper-parameter: learning rate; Search Space: 1e-2, 1e-3, 1e-4 | [2410.12096::aptab:paraGSL] |
| Efficiently acquiring external knowledge and up-to-date information is essential for effective reasoning and text generation in large language models (LLMs); Prompting advanced LLMs with reasoning capabilities to use search engines during inference is often suboptimal, as the LLM might not fully possess the capability on how to interact optimally with the search engine; This paper introduces Searc | [2503.09516::paper] |
| As shown in Table \ref{tab:instruction}, this template structures the model’s output into three parts in an iterative fashion: first, a reasoning process, then a search engine calling function, and finally, the answer. | [2503.09516::tab:instruction] |
| Methods: Direct Inference; NQ$^\dagger$: 0.134; TriviaQA$^\star$: 0.408; PopQA$^\star$: 0.140; HotpotQA$^\dagger$: 0.183; 2wiki$^\star$: 0.250; Musique$^\star$: 0.031; Bamboogle$^\star$: 0.120; Avg.: 0.181 | [2503.09516::tab:main] |
| Method: Search-R1-base (GRPO); NQ: 0.395; TriviaQA: 0.560; PopQA: 0.388; HotpotQA: 0.326; 2wiki: 0.297; Musique: 0.125; Bamboogle: 0.360; Avg.: 0.350 | [2503.09516::tab:ppo-grpo] |
| Method: Search-R1 w; mask; NQ: 0.480; TriviaQA: 0.638; PopQA: 0.457; HotpotQA: 0.433; 2wiki: 0.382; Musique: 0.196; Bamboogle: 0.432; Avg.: 0.431 | [2503.09516::tab:loss-mask] |
| Methods: Direct Inference; NQ$^\dagger$: 0.198; TriviaQA$^\star$: 0.531; PopQA$^\star$: 0.184; HotpotQA$^\dagger$: 0.217; 2wiki$^\star$: 0.253; Musique$^\star$: 0.045; Bamboogle$^\star$: 0.160; Avg.: 0.227 | [2503.09516::apx:tab:largerllm] |
| We present ReasonIR-8B, the first retriever specifically trained for general reasoning tasks; Existing retrievers have shown limited gains on reasoning tasks, in part because existing training datasets focus on short factual queries tied to documents that straightforwardly answer them; We develop a synthetic data generation pipeline that, for each document, our pipeline creates a challenging and r | [2504.20595::paper] |
| } As shown in Figure \ref{fig:fig1} and Table \ref{tab:main_bright}, \modelname outperforms existing retrievers and expensive LLM rerankers on both original queries and \reasonq, achieving nDCG@10 scores of 24. | [2504.20595::tab:main_bright] |
| Retriever: Closed-book; Query Type: -; MMLU: 71.1; GPQA: 31.3 | [2504.20595::tab:main_nlp] |
| Method: Llama3.1-8B; Query Type: original query; Bio.: 12.5; Earth.: 6.5; Econ.: 7.7; Psy.: 7.7; Rob.: 3.9; Stack.: 7.5; Sus.: 8.6; Leet.: 22.0; Pony: 17.1; AoPS: 10.5; TheoQ.: 7.4; TheoT.: 2.0; Avg.: 9.5 | [2504.20595::tab:abl_data] |
| Query Type: Original Query; Queries: 1; Nomic-v1.5: 0.121; GRIT-7B: 0.204 | [2504.20595::tab:decompose] |
| The rapid emergence of diverse large language models (LLMs) has spurred the development of LLM routers that assign user queries to the most suitable model; However, existing LLM routers typically perform a single-round, one-to-one mapping (i.e., assigning each query to a single model in isolation), which limits their capability to tackle complex tasks that demand the complementary strengt | [2506.09033::paper] |
| \rowcolor{white} Methods: Direct; General QA: 0.092; : 0.260; : 0.122; Multi-Hop QA: 0.140; : 0.266; : 0.026; : 0.040; : 0.135 | [2506.09033::tab:exp_main] |
| \rowcolor{white}Methods: Prompt LLM; NQ$^\dagger$: 0.300; : 0.437; TriviaQA: 0.580; : 0.694; PopQA: 0.340; : 0.409; HpQA$^\dagger$: 0.268; : 0.407; Avg.: 0.372; : 0.487 | [2506.09033::tab:exp_gen] |
| \rowcolor{white} Methods: Direct; General QA: 0.162; : 0.341; : 0.154; Multi-Hop QA: 0.215; : 0.304; : 0.081; : 0.112; : 0.196 | [2506.09033::tab:app_main] |
| \rowcolor{white} Methods: Prompt LLM; NQ$^\dagger$: 0.300; : 20.0; PopQA: 0.340; : 17.6; HpQA$^\dagger$: 0.268; : 20.1; 2wiki: 0.262; : 20.2 | [2506.09033::tab:app_cost] |
| Modern large language model (LLM) serving platforms deploy multiple models across different GPUs, requiring routers to direct incoming queries to appropriate LLMs; However, existing routing approaches primarily rely on static model attributes such as size or FLOPs to estimate serving costs; This static cost modeling fails to capture the dynamic behavior of real deployments, where the same model ca | [2608.14575::paper] |
| \makecell(l){Methods}: Modeling}; \makecell(c){Quality: \makecell(c){Cost; : ; : ; : ; :  | [2608.14575::tab:related_work] |
| Metric: \texttt{running_req_count}; Description: Active requests being processed | [2608.14575::tab:features] |
| GPU: H100--0; Models: Phi-3-mini \cite{abdin2024phi3technicalreporthighly}, Qwen2.5-14B \cite{yang2025qwen3} | [2608.14575::tab:gpu-layout] |
| Arrival: 15; Router: CARROT; Average: 6.451; Load: 12.903; Running: 5.946; Waiting: 6.957 | [2608.14575::tab:gpu-load-skew] |
| Multi-agent large language model (LLM) workflows have emerged as a powerful paradigm for solving complex, open-ended tasks through collaborative reasoning among specialized LLM agents, but they incur substantial operating costs due to repeated LLM invocations and long-horizon context accumulation; Existing cascade routing methods make one-shot, query-level decisions and cannot adapt to the dynamic | [2608.25992::paper] |
| Table \ref{tab:results_all} reports the main benchmark results on HumanEval Plus, MBPP, MATH-500, and ASQA, including task pass/precision rate, energy consumption, workflow execution time, and the LLM routing distribution for each method. | [2608.25992::tab:results_all] |
| \label{app:key_notations} Table \ref{tab:notations} summarizes the key notations used throughout this paper. | [2608.25992::tab:notations] |
| Predictor Variant: Structured path only; MAE: 0.0967; $\Delta$ MAE: +0.0247 | [2608.25992::tab:ablation_predictor] |
| Configuration: Full ProgRouter; Pass (%): 93.0; Energy (J): 4,796 | [2608.25992::tab:ablation_routing] |

## Paper findings

