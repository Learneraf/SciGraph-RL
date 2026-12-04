# SciGraph-RL — Phase 1 & Phase 2 实验与实现说明（`exp/phase2-sft-grpo`）

本分支保存了 **SciGraph-RL**（*Cost-Asymmetric Multi-Hop Graph Reinforcement Learning over Zero-LLM Native Scientific Heterogeneous Graphs*）截至 **Phase 2** 的完整代码框架、训练/评测脚本、可复现配置与全量实验产物，作为后续 **Phase 3** 新分支开展算法改进的基线对照存档。

---

## 一、 本分支已完成的核心工作

### 1. 算法架构与核心模块（`src/scigraph_rl/`）
1. **零 LLM 原生科学多模态异构图（`src/scigraph_rl/graph/`）**
   - **`LatexGraphBuilder`**（`latex_builder.py`）：直接解析 arXiv LaTeX 源码（`\section`、`\begin{table}`、`\begin{figure}`、`\begin{equation}`、`\ref`、`\cite`、`.bib`/`.bbl`），确定性构建 7 类节点（`PAPER` / `SECTION` / `PARAGRAPH` / `TABLE` / `FIGURE` / `EQUATION` / `BENCHMARK` Hub）与 5 类结构边（`CONTAINS` / `NEXT` / `REFERS_TO` / `CITES` / `EVALUATES_ON`），并包含多面板 `subfigure`/`subtable` 标签抗遮蔽及表格清理逻辑。
   - **`PDFFallbackGraphBuilder`**（`pdf_fallback.py`）：为纯 PDF 文献提供同构图谱退化构建。
   - **`HybridNodeRetriever`**（`retriever.py`）：纯 Python BM25 + 可选稠密向量 RRF 混合检索。
2. **成本非对称图 MDP 与 5 个原生工具（`src/scigraph_rl/env/`）**
   - 低成本图结构与检索工具（单步成本 `0.05`）：`search_nodes`、`jump_ref`、`expand_graph`
   - 低成本确定性表格计算沙箱（单步成本 `0.10`）：`query_table_python`（经 `table_sandbox.py` AST 安全校验后执行 pandas/numpy 计算）
   - 高成本视觉工具（单步成本 `1.00`）：`inspect_figure_vlm`（经 `vlm_client.py` 调用本地缓存 VLM `Qwen2.5-VL-7B-Instruct`，内置 PDF 转 PNG、图像降采样与磁盘 JSONL 缓存）
3. **防 Hacking 四项门控奖励与 `veRL 0.8.0` 接入（`src/scigraph_rl/reward/`, `src/scigraph_rl/rl/`）**
   - 奖励公式：`R_total = R_fmt + w_1 * R_ans + w_2 * R_evid + w_3 * R_cost`（`w1=1.0, w2=0.5, w3=0.4, gamma=0.5`；`R_evid` 结合已访问节点召回、已访问核验引用 F1 与未访问引用惩罚；`R_cost = exp(-gamma * total_cost)` 门控在 `R_ans >= 0.8` 且 `recall(E_valid, E*) >= 0.5` 之后）。
   - 提供对比配置：`configs/reward_ours.yaml`（`gamma=0.5`）、`configs/reward_ours_gamma12.yaml`（`gamma=1.2`）、`configs/reward_b4_uniform.yaml`（Graph-R1 风格统一成本基线 `B4`）。
   - `verl_tools.py` 与 `verl_reward_bridge.py`：原生适配 `veRL 0.8.0` `ToolAgentLoop` 生命周期与 Ray 跨进程轨迹重建（`[SCIGRAPH_TOOL_META:...]`）。
4. **基线与可核验综述渲染（`src/scigraph_rl/baselines/`, `src/scigraph_rl/survey/`）**
   - 实现 `B1` (`FlatTextRAGBaseline`)、`B2` (`StaticMultimodalLateFusionBaseline`)、`B3` (`PromptReActGraphAgent`) 与 `SurveySynthesizer`（强制过滤未在轨迹中真实访问的引用，生成 Markdown + Evidence Cards + BibTeX）。

### 2. 数据集构建与零泄漏划分（`scripts/`）
- **实证语料（LLM Routing + Reasoning-Intensive Retrieval 领域）**：抓取并解析 **40 篇**真实 arXiv LaTeX 论文，构建 `sciroute_graph.json`（5,746 个节点、10,343 条边、86 张可用数值表 DataFrame、250 张带真实图像路径的图表、45 条 `CITES`、48 条 `EVALUATES_ON`、1,038 条 `REFERS_TO`、7 个 `BENCHMARK` hub）。
- **`SciRoute-MMBench` 零泄漏切分**（`scripts/build_sciroute_qa.py`）：37 篇领域论文按 **28 篇训练 / 9 篇完全未见测试** 严格隔离：
  - `sciroute_train.parquet`：138 条样本
  - `sciroute_val.parquet`：19 条样本
  - `sciroute_test.jsonl`：69 条样本（`L1_figure_grounding=24, L1_table_argmax=14, L1_table_diff=14, L1_equation_lookup=11, L2_cross_paper_table=3, L2_citation_hop=3`）
- **域外 OOD 评测图谱**（`scripts/build_ood_eval_graphs.py`）：
  - `M3SciQA` 验证子集（`N=50`：25 `table` + 25 `figure`，172 篇论文、913 节点、848 边）
  - `PaperScope` Corpus-1 推理子集（`N=40`：4 个子任务各 10 题，500 篇论文、609 节点、695 边）

### 3. MetaX C550 训练与工程适配
- **VLM 视觉引擎适配**（`src/scigraph_rl/env/vlm_client.py`）：针对 `vllm-metax` 兼容，新增跨宿主/容器路径重映射、基于 `pypdfium2` + 线程锁 `_PDFIUM_LOCK` 的 PDF 图表转 PNG 渲染、高分辨率多面板图片降采样（单次最多 2 图）与 HTTP 400 自动降级重试。
- **SFT 冷启动训练（`B5`）**（`scripts/generate_sft_trajectories.py`, `scripts/train_sft_coldstart.py`）：经真实工具与 GPU 0 活体 VLM 缓存生成 138/138 条专家多轮轨迹（`r_ans=1.0`, `evid_f1_valid=1.0`, 非图题 `vlm_calls=0`）；在 `Qwen2.5-7B-Instruct` 上以 Assistant-only loss mask 训练 2 epoch LoRA（`r=16, alpha=32, lr=1.5e-4`，Epoch 1 均损 `0.2546` → Epoch 2 `0.0333`）并融合保存为 `B5`。
- **单卡 7B Multi-Turn GRPO 训练（`verl:0.8.0` on MetaX C550）**：
  - 将 `actor_rollout_ref.{actor,ref}.fsdp_config.model_dtype` 从默认的 `fp32`（47.48 GiB OOM）调整为 `bf16` + `layered_summon=True` + `max_model_len=6144` + `gpu_memory_utilization=0.38`，使单卡峰值显存稳定控制在 `~28.95 GiB`。
  - 分别训练 16 步（`batch=8, rollout_n=4`，每组 512 条多轮轨迹）得到 `B4 (Uniform-Cost)`、`Ours (gamma=0.5)` 与 `Ours (gamma=1.2)`，并通过 `scripts/merge_verl_ckpt.py` 显式将 FSDP LoRA 增量融合回 HF 权重并验证非零权重差值。

---

## 二、 实验结果汇总（来自 `results/eval_summary.md`）

### 1. `SciRoute-MMBench` Held-Out Test（N=69，9 篇未见测试论文）

| Method | Accuracy | Evid F1 | Table Acc | Fig Acc | Eq Acc | L2 Acc | Avg VLM Calls | Avg Cost | Avg Steps | Format OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1: Flat Text RAG | 0.015 | 0.012 | 0.000 | 0.042 | 0.000 | 0.000 | 0.00 | 0.050 | 1.00 | 1.000 |
| B2: Static Late-Fusion (k=1) | 0.261 | 0.432 | 0.464 | 0.083 | 0.273 | 0.000 | 1.00 | 1.100 | 2.00 | 1.000 |
| B2: Static Late-Fusion (k=2) | 0.232 | 0.406 | 0.357 | 0.125 | 0.273 | 0.000 | 2.00 | 2.100 | 3.00 | 1.000 |
| B2: Static Late-Fusion (k=3) | 0.246 | 0.422 | 0.464 | 0.042 | 0.273 | 0.000 | 3.00 | 3.100 | 4.00 | 1.000 |
| B3: Prompt ReAct Agent | 0.188 | 0.015 | 0.036 | 0.458 | 0.091 | 0.000 | 0.33 | 0.465 | 2.33 | 0.246 |
| **B5: SFT-Only Graph Agent** | **0.638** | **0.937** | 0.393 | 0.917 | 1.000 | 0.000 | **0.35** | **0.480** | 2.51 | 0.986 |
| **B4: Uniform-Cost Graph RL** | **0.652** | **0.952** | 0.393 | 0.958 | 1.000 | 0.000 | **0.35** | **0.480** | 2.51 | 0.986 |
| **Ours: SciGraph-RL (gamma=0.5)** | **0.638** | **0.937** | 0.393 | 0.917 | 1.000 | 0.000 | **0.35** | **0.480** | 2.51 | 0.986 |
| **Ours: SciGraph-RL (gamma=1.2)** | **0.638** | **0.937** | 0.393 | 0.917 | 1.000 | 0.000 | **0.35** | **0.480** | 2.51 | 0.986 |
| Ablation: Ours w/o Structural Edges | 0.609 | 0.749 | 0.393 | 0.875 | 0.909 | 0.000 | 0.35 | 0.480 | 2.51 | 0.986 |

### 2. 域外 OOD 评测

**`M3SciQA` Validation Sample（N=50：25 Table / 25 Figure）**

| Method | Ans Acc | Token F1 | MRR | Recall@3 | Evid F1 | VLM (Table) | VLM (Figure) | Avg VLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1: Flat Text RAG | 0.292 | 0.318 | 0.831 | 0.420 | 0.387 | 0.00 | 0.00 | 0.00 |
| B2: Static Late-Fusion (k=2) | 0.182 | 0.186 | 0.954 | 0.640 | 0.207 | 2.00 | 2.00 | 2.00 |
| B3: Prompt ReAct Agent | 0.172 | 0.180 | 0.588 | 0.340 | 0.082 | 0.12 | 0.60 | 0.36 |
| B5: SFT-Only Graph Agent | 0.082 | 0.090 | 0.000 | 0.000 | 0.000 | 0.04 | 0.00 | 0.02 |
| B4: Uniform-Cost Graph RL | 0.083 | 0.090 | 0.000 | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 |
| Ours: SciGraph-RL (gamma=0.5) | 0.091 | 0.099 | 0.000 | 0.000 | 0.000 | 0.04 | 0.00 | 0.02 |

**`PaperScope` Corpus-1 Reasoning Sample（N=40，4 个子任务）**

| Method | Paper Recall | Paper F1 | Token F1 | EM | Avg Steps | Avg VLM Calls | Avg Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1: Flat Text RAG | 0.046 | 0.040 | 0.037 | 0.000 | 1.00 | 0.00 | 0.050 |
| B3: Prompt ReAct Agent | 0.129 | 0.100 | 0.016 | 0.000 | 5.38 | 0.07 | 0.347 |
| B5: SFT-Only Graph Agent | 0.000 | 0.000 | 0.031 | 0.000 | 2.05 | 0.00 | 0.102 |
| B4: Uniform-Cost Graph RL | 0.000 | 0.000 | 0.031 | 0.000 | 2.02 | 0.00 | 0.101 |
| Ours: SciGraph-RL (gamma=0.5) | 0.000 | 0.000 | 0.031 | 0.000 | 1.98 | 0.00 | 0.099 |

### 3. 产物文件清单
- 图表与总结：[results/eval_summary.md](results/eval_summary.md)、[results/pareto_frontier.png](results/pareto_frontier.png) / `.svg`、[results/training_curves.png](results/training_curves.png) / `.svg`
- 评测原始指标：`results/eval_{b1,b2_k1,b2_k2,b2_k3,b3,b5_sft,b4_grpo,ours_grpo,ours_g12,ours_no_edges}.json`
- 端到端未见论文综述 Demo：[results/demo_survey.md](results/demo_survey.md)、[results/demo_survey.bib](results/demo_survey.bib)、[results/demo_evidence_cards.json](results/demo_evidence_cards.json)（10 步探索、总成本 `0.60`、22 张核验证据卡、0 条幻觉引用告警）

---

## 三、 当前诚实诊断与后续 Phase 3 改进规划

1. **SFT 过拟合与 RL 更新幅度不足（导致 `B5`/`B4`/`Ours` 分数接近）**：`B5` 在 138 条已成本最优的轨迹上训了 2 epoch（loss 降至 `0.0114`，初始策略熵仅 `0.043`），且 16 步 `lr=1e-5` LoRA GRPO 仅产生 `~3e-5 ~ 6e-5` 的权重变化。**Phase 3** 拟采用 1 epoch 混合成本探索 SFT + 更大 GRPO 学习率与步数（如 `lr=5e-5`、`40~50` 步、`rollout_n=6~8`），拉开 `B5` vs `B4` vs `Ours` 的成本-准确率 Pareto 差距。
2. **`L1_table_argmax` 与 `L2` 跨论文短板**：`search_nodes` 命中 `TABLE` 节点及 `query_table_python` 报错时缺少列名/前 3 行 schema 反馈，且训练集仅含 6 条 `L2` 样本。**Phase 3** 拟增强表格工具观察反馈并扩充训练集 `L2` 多跳比例至 `25%~30%`。
3. **OOD `paper_id` 过拟合**：微调模型在 `M3SciQA`/`PaperScope` 习惯传入不匹配的 `paper_id` 导致检索空命中（`MRR=0.0`）。**Phase 3** 拟在训练集中混入无 `paper_id` 约束的开放检索轨迹并增加空命中纠偏反馈。
4. **综述生成两阶段解耦**：将现有基于短 QA 训练的策略模型用于图谱搜证，再交由基础模型严格依据 `evidence_cards` 撰写长篇学术综述正文。

---

## 四、 复现命令

```bash
# 1. 宿主机单元测试（8/8）
PYTHONPATH=/home/metax/agent/src python3 -m unittest discover -s /home/metax/agent/tests -v

# 2. 启动 VLM 服务（GPU 0）与 veRL 容器（GPUs 2,3,5,6；不动 GPU 4 router-experiments）
bash docker/start_vllm_vlm.sh
bash docker/start_verl_train.sh

# 3. 容器内 SFT 轨迹合成与冷启动训练
docker exec scigraph-rl-train env PYTHONPATH=/workspace/src PYTHONUNBUFFERED=1 /opt/conda/bin/python /workspace/scripts/generate_sft_trajectories.py
docker exec scigraph-rl-train bash -c "unset MACA_VISIBLE_DEVICES; CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 /opt/conda/bin/python /workspace/scripts/train_sft_coldstart.py --epochs 2 --lr 1.5e-4"

# 4. 容器内 7B LoRA GRPO 训练与权重融合（以 Ours gamma=0.5 为例）
docker exec scigraph-rl-train bash -c "set -o pipefail; CUDA_VISIBLE_DEVICES=2 N_GPUS=1 TP_SIZE=1 MODEL_PATH=/workspace/checkpoints/qwen2.5-7b-sft-merged TRAIN_FILES=/workspace/data/processed/sciroute_train.parquet VAL_FILES=/workspace/data/processed/sciroute_val.parquet TOOL_CONFIG=/workspace/configs/verl_grpo_tools_sciroute.yaml REWARD_MODE=ours LORA_RANK=16 LORA_ALPHA=32 LR=1e-5 MODEL_DTYPE=bf16 PARAM_OFFLOAD=True OPT_OFFLOAD=True GPU_MEM_UTIL=0.38 MAX_MODEL_LEN=6144 MAX_NUM_SEQS=32 TRAIN_BATCH_SIZE=8 ROLLOUT_N=4 MAX_TURNS=5 TOTAL_STEPS=16 SAVE_FREQ=16 EXPERIMENT_NAME=grpo_ours_g05 bash /workspace/scripts/run_grpo_train.sh"
docker exec scigraph-rl-train /opt/conda/bin/python /workspace/scripts/merge_verl_ckpt.py --actor-dir /workspace/checkpoints/verl/grpo_ours_g05/global_step_16/actor --target-dir /workspace/checkpoints/qwen2.5-7b-grpo-ours-merged

# 5. 图表与汇总报告生成
docker exec scigraph-rl-train /opt/conda/bin/python /workspace/scripts/plot_results.py
```
