# SciGraph-RL: Cost-Asymmetric Multi-Hop Graph RL for Multimodal Scientific Survey

A research-grade skeleton implementing **Cost-Asymmetric Multi-Hop Graph Reinforcement Learning** over **Zero-LLM Native Scientific Heterogeneous Graphs**, built for **MetaX C550 (MACA) GPUs** with `vllm-metax` and `veRL 0.8.0`.

## Core Innovations

1. **Zero-LLM Native Scientific Heterogeneous Graph (`src/scigraph_rl/graph/`)**
   - Directly parses arXiv LaTeX sources (`\section`, `\begin{table}`, `\begin{figure}`, `\begin{equation}`, `\ref`, `\cite`, `.bib`/`.bbl`) without LLM triple-extraction hallucinations.
   - Connects papers via `CITES` edges and 2-hop `BENCHMARK` hub nodes (`RouterBench`, `MT-Bench`, `BRIGHT`, `M3SciQA`, `PaperScope`, etc.).
   - Provides a unified `PDFFallbackGraphBuilder` producing the identical schema for standalone PDFs.

2. **Cost-Asymmetric Graph MDP & 5 Tools (`src/scigraph_rl/env/`)**
   - `search_nodes` (`0.05`), `jump_ref` (`0.05`), `expand_graph` (`0.05`): millisecond-level graph traversal & hybrid BM25/dense retrieval.
   - `query_table_python` (`0.10`): AST-validated pandas/numpy sandbox eliminating arithmetic hallucinations on tables.
   - `inspect_figure_vlm` (`1.00`): high-cost cached VLM reader (`DiskCachedVLMClient`) invoked selectively for visual charts/plots.

3. **Anti-Hacking 4-Term Gated Reward & Anti-Premature-Stopping (`src/scigraph_rl/reward/`, `src/scigraph_rl/rl/`)**
   - `R_total = R_fmt + w_1 * R_ans + w_2 * R_evid + w_3 * R_cost`
   - Rewards cross-paper evidence set coverage (`F1` over visited & verified citations) and gates cost efficiency (`exp(-gamma * total_cost)`) strictly behind correctness + evidence recall thresholds.
   - Includes `configs/reward_b4_uniform.yaml` for exact Graph-R1 style uniform-cost ablations and `veRL 0.8.0` `BaseTool` adapters (`src/scigraph_rl/rl/verl_tools.py`).

## Quick Verification (Host Python, Zero Extra Installs)

```bash
PYTHONPATH=/home/metax/agent/src python3 -m unittest discover -s /home/metax/agent/tests -v
PYTHONPATH=/home/metax/agent/src python3 /home/metax/agent/scripts/run_demo.py
```

## MetaX GPU Container Setup

Existing containers (`router-experiments` on GPU 4) are left completely untouched. Launch VLM (`GPU 0`) & veRL (`GPUs 2,3,5,6`) containers cleanly, and run single-GPU MetaX GRPO/eval on `GPU 2`:

```bash
bash docker/start_vllm_vlm.sh     # GPU 0 -> Qwen2.5-VL-7B-Instruct on :24530
bash docker/start_verl_train.sh   # GPUs 2,3,5,6 -> scigraph-rl-train (veRL 0.8.0)
```

## Phase 2 Experiment Snapshot (`exp/phase2-sft-grpo`)

- Full implementation notes, reproduction commands, diagnostics, and Phase 3 roadmap: see [README_PHASE2.md](README_PHASE2.md).
- Benchmark comparison & ablation tables (`SciRoute-MMBench` held-out N=69, `M3SciQA` N=50, `PaperScope` N=40): see [results/eval_summary.md](results/eval_summary.md) and [results/pareto_frontier.png](results/pareto_frontier.png).
- End-to-end verified multimodal survey demo over unseen papers: [results/demo_survey.md](results/demo_survey.md) + [results/demo_survey.bib](results/demo_survey.bib).

## Graph Building & Benchmark Inspection

```bash
PYTHONPATH=/home/metax/agent/src python3 scripts/build_graph.py --input-dir data/raw/papers --output data/processed/scigraph.json
PYTHONPATH=/home/metax/agent/src python3 scripts/inspect_datasets.py
```
