# SciGraph-RL — Phase 3 实验与实现说明（`exp/phase3-rl-separation`，审校收敛版）

本分支在 Phase 2 基线（`exp/phase2-sft-grpo`）的基础上，完成了 [docs/PHASE3_PLAN.md](docs/PHASE3_PLAN.md) 的主体工程框架与首轮单种子实验（P0 修复、受控双初始化 GRPO、单表双模态补充集、域外指标补全及 9 篇未见论文证据摘录与综述流程演示）。所有冻结测试集、原始 PDF 及历史 Phase 2 产物均保持只读未改。

> **审校结论摘要**：在现有冻结 v1 SciRoute 标签与预设代理工具成本（`0.05/0.10/1.00`）下，GRPO 相比 SFT 减少了工具开销并改善了格式合规性；成本非对称奖励在 `exploratory` 初始化下相对统一成本 `B4_matched` 获得了更明显的降本效果（但在 `clean` 初始化下成本反而高约 26.4%）；结构边消融支持图结构对定位任务的帮助。同时，独立核查确认了 v1 标准答案勘误、`PaperScope` 构图泄漏、无视觉必需对照题、OOD 指标排序与混合评分口径、单随机种子（`seed=42`）及综述演示的抽取式边界等问题，均已如实披露于下文，并转入下一轮（v2）整改。

---

## 一、 核心工程实现与已核实项

### 1. P0 阻断项修复（Module A）
1. **表格沙箱单命名空间与安全加固（P0-1：`src/scigraph_rl/env/table_sandbox.py`, `scripts/generate_sft_trajectories.py`）**
   - 统一 Python `exec` 为单命名空间 `exec_ns`，修复 `lambda` 与推导式 `NameError`；
   - AST 校验拦截 pandas/numpy I/O 与高开销求值，子进程 Worker 启用超时与 `RLIMIT_AS` 限制；
   - `generate_sft_trajectories.py` 强制真工具执行门禁（`r_ans >= 0.99`, `evid_f1_valid >= 0.99`），并修复宿主（`/home/metax/agent`）与容器（`/workspace`）图像路径解析（剔除 `.eps`/`.ps`）。
2. **28 篇诱导训练子图零泄漏隔离（P0-2：`scripts/build_sciroute_qa.py`, `configs/verl_grpo_tools_sciroute_train*.yaml`, `scripts/run_grpo_train.sh`）**
   - 从 `sciroute_graph.json` 诱导生成 28 篇训练论文子图 `data/processed/sciroute_train_graph.json`，已核实与 9 篇测试论文无重叠，重跑全部 167 次开放检索命中测试论文 **`0/167`**；
   - `run_grpo_train.sh` 启动前强制校验 `TOOL_CONFIG` 指向 `sciroute_train_graph.json`。
3. **防篡改 HMAC Trajectory 鉴权（P0-3：`src/scigraph_rl/rl/verl_tools.py`, `src/scigraph_rl/rl/verl_reward_bridge.py`）**
   - 使用环境变量密钥 `SCIGRAPH_TRACE_HMAC_KEY` 对轨迹元数据做 HMAC-SHA256 签名；未签名或伪造 `[SCIGRAPH_TOOL_META:...]` 严格拒绝并记录 `missing_trace_rejected`。
4. **工具可恢复反馈与超时容错（`src/scigraph_rl/env/tools.py`, `src/scigraph_rl/env/vlm_client.py`）**
   - `search_nodes` 对 `TABLE` 节点返回列名与前 2 行预览，0 命中时提示放宽过滤；`query_table_python` 报错时返回 `columns`/`dtypes`/`df.head(3)`；`vlm_client.py` 捕获网络异常返回 `ok=False` 且不写缓存。

### 2. 训练数据、受控对照与单种子 GRPO 运行（Modules B & C）
- **训练集（严格限定于 28 篇训练论文）**：`sciroute_train.parquet` 167 条（`L2_citation_hop=24`, `L2_cross_paper_table=11`, `L2` 占比 `21.0%`；`L1_figure_grounding=59`, `L1_equation_lookup=30`, `L1_table_argmax=21`, `L1_table_diff=21`, `L1_dual_modal=1`）；`sciroute_val.parquet` 20 条（注意：当前 `run_grpo_train.sh` 关闭了训练期周期验证，下一轮将开启）。
- **单表双模态补充集**：新增 `data/processed/sciroute_test_dual_visual.jsonl`（22 条，**全部来自单篇未见论文 `2504.20595` 的同一张主表**；均为可查表题，无“必须看图”对照题）。
- **受控对照配置**：
  - `B4_matched`（`configs/reward_b4_matched.yaml` + `configs/env_config_b4_uniform.yaml`）：与 `Ours` 奖励结构与权重完全一致（`w_ans=1.0, w_evid=0.5, w_cost=0.4, gamma=0.5`），仅将 5 类工具代理成本统一设为 `0.25`；
  - `Ours (gamma=1.5)`（`configs/reward_ours_gamma15.yaml`）：固定 `w_cost=0.4` 仅调 `gamma=1.5`；
  - 历史 `configs/reward_b4_uniform.yaml` 保持只读未动，标记为 `B4_simplified`。
- **双初始化 SFT（`1 epoch`, `lr=1e-4`, `grad_accum=4`, `max_length=4608` 100% 保留）**：
  - `B5_clean`（167 条，非图 VLM 调用 = `0`），loss `0.8829 → 0.1691`；
  - `B5_exploratory`（167 条，非图 VLM 调用 = `38`），loss `0.8832 → 0.1780`。
- **GRPO 稳定性调优（MetaX C550 GPU 2，全部 5 组均为单种子 `seed=42`）**：
  - Pre-Flight 压测切至 `LORA_RANK=24, LORA_ALPHA=48, ROLLOUT_N=4, TRAIN_BATCH_SIZE=8`（峰值 `44.50 GiB`，`~96.5s/step`）；
  - 首轮 `LR=5e-5, KL_COEF=0.0005` 在第 6 步发生 KL 爆炸并坍塌后，止损清理并调稳为 **`LR=1.5e-5, KL_COEF=0.01, MAX_PROMPT_LEN=1536, MAX_RESPONSE_LEN=4096, MAX_MODEL_LEN=6144, MAX_TURNS=7, TOTAL_STEPS=36`**；
  - 5 组 36 步 GRPO 均完成训练且 `exec_missing_trace=0`，合并权重通过非零差值校验（`max_abs_diff = 1.22e-4`）。

---

## 二、 实验结果汇总（现有 v1 标签与预设代理成本口径，来自 [results/eval_summary.md](results/eval_summary.md)）

> **重要口径提示**：
> 1. 下列 `SciRoute-MMBench` 与 `sciroute_dual_visual` 分数均是**现有冻结 v1 标签下的得分**（已知 `2504.20595::tab:main_nlp` 存在 `\modelname` 过滤与同名多 Query Type 行截断错误，详见第四节）。
> 2. 成本为预设代理成本（`0.05/0.10/1.00`），并非实测端到端延迟或费用。
> 3. 括号内为按 9 篇测试论文聚类的 95% Bootstrap CI，仅覆盖测试样本不确定性，不覆盖训练随机种子方差（5 组均仅 `seed=42`）。

### 1. 冻结 `SciRoute-MMBench`（N=69，现有 v1 标签下得分）

| Method | Phase / Init | v1 Accuracy [95% CI] | Evidence F1 [95% CI] | Avg Proxy Cost [95% CI] | VLM Calls [95% CI] | Steps | Format OK |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| B3: Prompt ReAct (`b3_p3`) | Phase 3 / base | 0.246 [0.118, 0.373] | 0.014 [0.000, 0.041] | 0.404 [0.274, 0.540] | 0.290 [0.175, 0.424] | 2.130 | 0.290 |
| B5: SFT（历史 Phase 2） | Phase 2 | 0.638 [0.527, 0.776] | 0.937 [0.882, 0.986] | 0.480 [0.378, 0.611] | 0.348 [0.244, 0.482] | 2.507 | 0.986 |
| B5_clean | Phase 3 / clean | 0.739 [0.646, 0.824] | 0.942 [0.881, 0.984] | 0.715 [0.594, 0.850] | 0.565 [0.450, 0.706] | 2.899 | 0.797 |
| B4_matched (`clean`) | Phase 3 / clean | 0.725 [0.608, 0.824] | 0.908 [0.828, 0.972] | 0.264 [0.197, 0.341] | 0.130 [0.066, 0.210] | 2.275 | 0.927 |
| Ours (`gamma=0.5`, `clean`) | Phase 3 / clean | 0.739 [0.672, 0.810] | 0.918 [0.839, 0.975] | 0.333 [0.254, 0.445] | 0.203 [0.120, 0.321] | 2.319 | 0.971 |
| Ours w/o edges (`clean`) | Phase 3 / clean | 0.667 [0.608, 0.733] | 0.686 [0.494, 0.814] | 0.454 [0.365, 0.563] | 0.319 [0.230, 0.431] | 2.522 | 0.957 |
| B5_exploratory | Phase 3 / exploratory | 0.725 [0.625, 0.833] | 0.913 [0.815, 0.986] | 0.917 [0.826, 1.037] | 0.783 [0.689, 0.907] | 2.957 | 0.783 |
| B4_matched (`exploratory`) | Phase 3 / exploratory | 0.710 [0.620, 0.804] | 0.932 [0.865, 0.981] | 0.392 [0.281, 0.520] | 0.261 [0.146, 0.396] | 2.377 | 0.942 |
| Ours (`gamma=0.5`, `exploratory`) | Phase 3 / exploratory | 0.710 [0.615, 0.807] | 0.918 [0.827, 0.978] | 0.188 [0.140, 0.259] | 0.058 [0.011, 0.133] | 2.174 | 0.986 |
| Ours (`gamma=1.5`, `exploratory`) | Phase 3 / exploratory | 0.696 [0.600, 0.810] | 0.913 [0.827, 0.972] | 0.173 [0.125, 0.231] | 0.043 [0.000, 0.100] | 2.145 | 0.971 |

按起点的受控配对结论（9 篇论文聚类 Bootstrap）：
- **`clean` 起点**：`ours_grpo_clean` 相对 `b5_clean` 准确率点估计相同（`0.739`），格式合规率提升（`0.797 → 0.971`），代理成本差 `-0.382 [-0.492, -0.276]`、VLM 差 `-0.362 [-0.468, -0.265]`、Evidence F1 `0.942 → 0.918`；但相对 `b4_matched_clean`，代理成本**高约 26.4%**（`0.333` vs `0.264`），准确率差 `+0.0145 [-0.0395, +0.0769]` **不具统计显著性**。
- **`exploratory` 起点**：`ours_grpo_exploratory` 相对 `b4_matched_exploratory` 准确率点估计相同（`0.710`，差 `0.000 [-0.041, 0.038]`，不能解释为证明等效），代理成本下降 **51.9%**（差 `-0.204 [-0.297, -0.119]`）、VLM 调用下降 77.8%（`0.261 → 0.058`）、Evidence F1 略降（`0.932 → 0.918`）。
- **`gamma` 敏感度（`0.5 → 1.5`）**：总 VLM 调用由 4 次降至 3 次，代理成本差 `-0.0152 [-0.0735, +0.0268]`（跨零），仅观察到下降趋势，尚不足以证明平滑可控性。
- **结构边消融**：`ours_no_edges_clean` 相对 `ours_grpo_clean` 准确率 `0.739 → 0.667`、Evidence F1 `0.918 → 0.686`、代理成本 `0.333 → 0.454`，支持图结构边对定位任务的帮助。

### 2. 单表双模态补充集 `sciroute_dual_visual`（N=22，单篇单表 `2504.20595`，现有 v1 标签下得分）

| Method | Init | v1 Accuracy | Evidence F1 | Avg Proxy Cost | Avg VLM | Steps | Format OK |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| B3: Prompt ReAct (`b3_p3`) | base | 0.273 | 0.000 | 0.418 | 0.182 | 3.546 | 0.000 |
| B5_clean | clean | 0.136 | 0.227 | 0.543 | 0.227 | 6.409 | 0.136 |
| B4_matched (`clean`) | clean | 0.818 | 0.909 | 0.423 | 0.273 | 2.273 | 0.818 |
| Ours (`gamma=0.5`, `clean`) | clean | 0.909 | 1.000 | 0.150 | 0.000 | 2.000 | 1.000 |
| B5_exploratory | exploratory | 0.409 | 0.455 | 0.457 | 0.182 | 5.227 | 0.636 |
| B4_matched (`exploratory`) | exploratory | 0.909 | 0.955 | 0.196 | 0.045 | 2.046 | 0.955 |
| Ours (`gamma=0.5`, `exploratory`) | exploratory | 0.909 | 1.000 | 0.150 | 0.000 | 2.000 | 1.000 |
| Ours (`gamma=1.5`, `exploratory`) | exploratory | 0.864 | 1.000 | 0.150 | 0.000 | 2.000 | 1.000 |

> **口径限定**：22 题全部来自同一张表且均可查表作答，无必须看图的对照题；`Ours` 在该单表集上全部选择查表路线（0 次 VLM），现有 v1 标签下准确率为 `0.909`，尚不能据此声称具备双向多模态路由判断能力。

### 3. 域外 OOD 评测：`M3SciQA`（N=50）与 `PaperScope`（N=40）

| Method | Phase | M3SciQA Mixed Score | M3SciQA MRR* | `reference_only_mrr`* | `joint_paper_recall` | M3SciQA VLM | PaperScope Recall (leaked†) | PaperScope F1 (leaked†) | PaperScope MRR (leaked†) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B5 / Ours（历史 Phase 2） | Phase 2 | 0.082–0.091 | 0.000 | N/A | N/A | 0.020 | 0.000 | 0.000 | N/A |
| B3: Prompt ReAct (`b3_p3`) | Phase 3 | 0.181 | 0.522 | 0.392 | 0.100 | 0.360 | 0.159 | 0.124 | 0.190 |
| B5_clean | Phase 3 | 0.216 | 0.734 | 0.574 | 0.020 | 0.420 | 0.080 | 0.073 | 0.046 |
| B4_matched (`clean`) | Phase 3 | 0.215 | 0.699 | 0.579 | 0.000 | 0.100 | 0.350 | 0.316 | 0.300 |
| Ours (`gamma=0.5`, `clean`) | Phase 3 | 0.221 | 0.533 | 0.513 | 0.000 | 0.140 | 0.415 | 0.345 | 0.287 |
| B5_exploratory | Phase 3 | 0.245 | 0.737 | 0.577 | 0.000 | 1.040 | 0.080 | 0.073 | 0.062 |
| B4_matched (`exploratory`) | Phase 3 | 0.177 | 0.631 | 0.591 | 0.000 | 0.300 | 0.310 | 0.276 | 0.181 |
| Ours (`gamma=0.5`, `exploratory`) | Phase 3 | 0.173 | 0.588 | 0.528 | 0.000 | 0.220 | 0.330 | 0.303 | 0.256 |
| Ours (`gamma=1.5`, `exploratory`) | Phase 3 | 0.165 | 0.595 | 0.535 | 0.000 | 0.080 | 0.345 | 0.306 | 0.254 |

> `*` `M3SciQA Mixed Score` 为 30 题 Token F1 与 20 题 Exact Match 的平均，非纯答对率；`eval_benchmarks.py` 提取论文排序为 `cited_nodes + sorted(visited_nodes)`（后半段按节点 ID 字母序排列，非检索相关性排序）；图谱直接包含标注 `evidence_reference` 段落，属于受限检索场景。`Ours (clean)` 的 `reference_only_mrr=0.513` 低于 `B5_clean (0.574)` 与 `B4_matched (0.579)`。
> `†` `PaperScope` 构图脚本（`scripts/build_ood_eval_graphs.py`）读取了测试样本的 `answer_docs_links` 构建概念 Hub 连边，构成评测侧泄漏，当前指标仅留作历史记录、不作为独立域外泛化证据。

---

## 三、 9 篇未见论文证据摘录与综述流程演示（Module D）

使用 `ours_grpo_clean` 运行 [scripts/run_survey_demo.py](scripts/run_survey_demo.py) 覆盖全部 9 篇未见测试论文：
- **Stage 1**：提示词由程序注入目标表格标题并明确要求调用图检索与表格 Python，完成 9/9 篇论文覆盖（18 步、0 次 VLM、代理成本 `1.35`、`hallucination_warnings=[]`）。该开销包含显式流程引导作用。
- **Stage 2**：远程调用 `:24530`（16K 上下文）因原始 `evidence_cards` JSON 超长返回 `HTTP 400`；使用 `--stage2-local-fallback` 生成的 [results/demo_survey.md](results/demo_survey.md) 主体为 9 张表的首行摘录（部分含多级表头或原始 LaTeX）与 9 条表名。[results/demo_verification.json](results/demo_verification.json) 的 `checked_claims = 18` 包含这 9 条表名，且 `verify_survey_claims` 仅做词法、引用存在性与数值一致性校验，明确不认证语义蕴含。

---

## 四、 经独立审计确认的问题与下一轮（v2）整改计划

1. **主测试集与双模态集标准答案勘误**：`build_sciroute_qa.py` 过滤含 `\` 的方法名并丢弃同名不同 `Query Type` 的后续行，导致 `test_tab_max_35`/`test_dual_0`（错标 `GRIT-7B`，应为 `ReasonIR`）、`test_tab_max_37`/`test_dual_9`（错标 `Contriever`，应为 `ReasonIR`）、`test_l2tab_64`（漏算 `74.7`）错误，并存在未指定 `Query Type` 的歧义题及跨指标（ARC/Avg vs MMLU）相减题。将保留冻结 v1 文件不动，另建 v2 纠错版并统一重评。
2. **OOD 构图泄漏与指标修正**：重写无测试标注关联的 `PaperScope v2` 图谱；在 `eval_benchmarks.py` 中保留真实检索顺序替代 `sorted(visited_nodes)`；分开报告 `M3SciQA` 的 Exact Match 与 Token F1。
3. **补齐关键对照**：新增真正必须依赖图像视觉内容的对照题；新增包含全部表格/公式/图注/段落文本的无边平面检索基线 `B1_fulltext`（当前 `B1` 仅检索 `PARAGRAPH`/`PAPER` 节点）。
4. **多种子训练与复现溯源**：对主对比补充独立随机种子并在 `run_grpo_train.sh` 中启用验证集监控；在结果 JSON 中记录真实 checkpoint 路径、git commit、数据哈希及实测端到端延迟/Token 开销（当前结果中模型字段统一记录为 `policy`）。
5. **综述质量独立评估**：压缩 Stage 2 证据载荷以在 16K 上下文内完成真正的方法对比综述生成，并对代表性科研声明做人工核验。

---

## 五、 产物清单与验证

- 评测总表与图表：[results/eval_summary.md](results/eval_summary.md)、[results/pareto_frontier.png](results/pareto_frontier.png) / `.svg`、[results/pareto_frontier_dual_visual.png](results/pareto_frontier_dual_visual.png) / `.svg`、[results/training_curves.png](results/training_curves.png) / `.svg`
- 评测原始 JSON：`results/eval_{b3_p3,b5_clean,b4_matched_clean,ours_grpo_clean,ours_no_edges_clean,b5_exploratory,b4_matched_exploratory,ours_grpo_exploratory,ours_g15_exploratory}.json`
- 训练日志与 Rollouts：`results/logs/{b4_matched_clean,ours_clean,b4_matched_exploratory,ours_exploratory,ours_g15_exploratory}.log`、`results/rollouts_grpo_*`
- 演示产物：[results/demo_survey.md](results/demo_survey.md)、[results/demo_survey.bib](results/demo_survey.bib)、[results/demo_evidence_cards.json](results/demo_evidence_cards.json)、[results/demo_verification.json](results/demo_verification.json)
- 回归测试：`PYTHONPATH=/home/metax/agent/src python3 -m unittest discover -s /home/metax/agent/tests -v`（35 项测试全部通过；注：测试校验工具逻辑与评测一致性，不替代人工核对论文原始表格标准答案）
