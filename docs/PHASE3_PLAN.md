# SciGraph-RL Phase 3 实施方案 v2（`exp/phase3-rl-separation`）

**当前分支**：`exp/phase3-rl-separation`（从 `exp/phase2-sft-grpo` `ae810e1` 切出）  
**修订说明**：本方案已结合 `codex` 只读独立挑刺评审（`session_id: 01a23f16-a35f-7e33-81bd-c5439450cd72`）的结论修订至 **v2**，在正式改代码与开训前补齐了全部 **3 项 P0 阻断修复**及 **P1/P2 科学公平性、工程稳定性约束**。

**核心目标**：消除 Phase 2 暴露的沙箱执行、数据构图与激励机制瓶颈，使 **`Ours`（成本非对称 GRPO）**、**`B4_matched`（严格对齐的统一成本 GRPO）** 与 **`B5`（SFT 冷启动）** 在准确率与 VLM 调用成本前沿（Pareto Frontier）上实现清晰分化，修复 **`L1_table_argmax` 与 `L2` 多跳短板**，恢复 **域外 OOD 检索迁移能力（`M3SciQA` / `PaperScope`）**，并升级可溯源综述渲染链路。

---

## 一、 Phase 2 实证根因诊断（经源码与离线探针核实）

基于对 `results/eval_summary.md`、`results/eval_ours_grpo.json`、`results/logs/*.log` 及 1,536 条 rollout 记录的核查，Phase 2 问题归因如下：

1. **P0｜`L1_table_argmax`（`1/14 = 0.071`）与 `L2_citation_hop`（`0/3 = 0.000`）失败主因：沙箱作用域 `NameError` + SFT 缺少结果核验**
   - `src/scigraph_rl/env/table_sandbox.py:148-170` 调用 `exec(compiled, exec_globals, exec_locals)` 时传入了两个分离的命名空间字典：赋值语句 `bad = {...}` 写入 `exec_locals`，而 `df[col].apply(lambda s: ... bad)` 中的 `lambda` 在全局命名空间 `exec_globals` 查找自由变量 `bad`，确定性报错 `NameError: name 'bad' is not defined`（不是引号转义问题）。
   - 该错误在 `data/processed/sciroute_sft_train.jsonl` 中导致全部 19 条 `L1_table_argmax` 与 4 条 `L2_citation_hop` 轨迹表格调用均失败；而 `scripts/generate_sft_trajectories.py:385` 直接填入 `gold_answer` 计算奖励、未断言 `res.ok` 与 `res.meta["result"] == gold_answer`，放过了失败样本。
2. **P0｜全图训练存在开放检索测试集暴露风险（`configs/verl_grpo_tools_sciroute.yaml:5`）**
   - Phase 2 训练脚本加载的是包含全部 40 篇论文的完整图 `data/processed/sciroute_graph.json`。虽然 Phase 2 SFT 因全程显式传 `paper_id` 未访问测试论文，但离线审计复现显示：只要移除 SFT 查询中的 `paper_id`，**140 次开放检索中有 46 次返回冻结测试论文节点**。
   - 因此，Phase 3 若引入不带 `paper_id` 的开放式 `search_nodes`，**必须先构建并切换为严格仅含 28 篇训练论文的诱导子图** `sciroute_train_graph.json`。
3. **P0｜Reward 文本回退路径可被模型输出伪造（`src/scigraph_rl/rl/verl_reward_bridge.py:51-92`）**
   - 当缺少可信后端 `scigraph_trace` 时，`verl_reward_bridge.py` 直接从 `solution_str` 解析 `[SCIGRAPH_TOOL_META:...]` 还原轨迹且不区分标签来源；离线探针表明模型只需伪造一行该标签即可令同一答案得分从 `0.9` 跃升至 `1.9`。
   - 此外，现有 rollout 导出文本重算分数与后端实际打分存在少量不一致（`B4` 12/512、`g0.5` 3/512、`g1.2` 5/512），说明导出文本在超长截断时未必完整覆盖末轮工具响应。
4. **RL 与 SFT 区分度不足（`B5 0.638` vs `B4 0.652` vs `Ours 0.638`）的修正诊断**
   - 首步真实策略熵本身偏低（`g0.5` 第 1 步约 `0.0403`、`dryrun_7b.log` 为 `0.043`）；128 个 prompt group 中已有 `58` 组（`g0.5`）/`51` 组（`B4`）reward 存在组内方差，但 **仅 `7` 组（`g0.5`）/`4` 组（`B4`）在 VLM 调用次数上有组内方差**（因为图题大多按结构边走固定模板）。
   - 同时 Phase 2 的 `B4`（`reward_fn.py:130-145`）同时拿掉了 `r_evid`、未访问引用惩罚与成本门控，本身不是只改变工具单价的严格受控消融基线。
5. **`L2` 样本稀缺的精确结构原因（`scripts/build_sciroute_qa.py:349,389`）**
   - `train+val` 合计只有 7 条 `L2` 题（训练集中 4 条引用跳 + 2 条跨表），远未触发代码里的 12/20 上限；主因是每篇论文对去重、citation 仅取第一张表第一个指标切片，且题目文本直接暴露了目标表标题与段落 ID，无需真正图结构消歧。
6. **域外 OOD（`M3SciQA` / `PaperScope`）归因修正**
   - `data/processed/ood_m3sciqa_test.jsonl` 的 **50/50 题均显式包含 `[Anchor paper: <arxiv_id>]`**（并非缺少论文 ID）；
   - `scripts/build_ood_eval_graphs.py:65` 将 `M3SciQA` 的表格图片也存为 `FIGURE`（图内零 `TABLE` 节点），微调模型按 `node_types=["TABLE"]` 过滤会直接返回空结果；`ood_paperscope_graph.json` 则仅含论文标题、概念段落与 hub，无正文表格/公式；
   - `m3sciqa_loader.py:89` 的 `MRR` 只要命中 `anchor` 就计 `1.0`（`gold_papers = [anchor, ref]`），因此需要补充**只算引用论文的 `reference_only_mrr` 与联合召回 `joint_paper_recall`**。
7. **冻结图题评测天花板（`scripts/build_sciroute_qa.py:289`）**
   - 冻结的 24 道 `L1_figure_grounding` 题答案为图像 `node_id`，多数可通过正文 `REFERS_TO` 邻接直接定位，本身难充分区分“必须真读图”与“可由表格替代”的场景。

---

## 二、 零泄漏与硬件隔离硬性约束

- **历史评测基准严格冻结（禁止改动或重抽）**：
  - `data/processed/sciroute_test.jsonl`（**69 题**，源自 **9 篇**未见测试论文）
  - `data/processed/sciroute_graph.json`（仅用于最终测试集评测，严禁在训练期加载）
  - `data/processed/ood_m3sciqa_test.jsonl`（**50 题**）与 `ood_m3sciqa_graph.json`（172 篇论文）
  - `data/processed/ood_paperscope_test.jsonl`（**40 题**）与 `ood_paperscope_graph.json`（500 篇论文）
- **严格诱导训练子图（P0-2）**：
  - 固化 28 篇训练论文 / 9 篇测试论文清单；生成 **`data/processed/sciroute_train_graph.json`**，只保留两端节点均属于 28 篇训练论文（且 `BENCHMARK` hub 仅链接训练论文）的节点、边与文本观察，**零包含** 9 篇测试论文节点/引用/文本。
  - 在代码测试中强制断言：对 `sciroute_train_graph.json` 执行 140 次无过滤 `search_nodes`、`jump_ref`、`expand_graph`，返回测试论文节点数为 **0/140**。
- **GPU 隔离**：GPU 0 `scigraph-vlm-metax`（`:24530`）保持服务；GPU 4 `router-experiments` 绝对不动；训练与评测独占 GPU 2（`scigraph-rl-train`）。

---

## 三、 Phase 3 核心改动方案（Modules A–D）

### Module A：沙箱、工具自纠与不可伪造 Reward 链路（含 P0 修复）
1. **修复 `src/scigraph_rl/env/table_sandbox.py`（P0-1）**：
   - 将 `exec(compiled, exec_globals, exec_locals)` 改为**单命名空间字典 `exec(compiled, exec_ns)`**（`exec_ns` 内置受控 `__builtins__`, `df`, `pd`, `np`, `math`），彻底消除 `lambda`/推导式找不到局部变量 `bad` 的 `NameError`；
   - 收紧 AST 黑名单与属性访问校验，封堵 pandas I/O（如 `to_csv`、`to_json`、`to_pickle`、`read_*`、`eval`、`query`）与高风险调用，并在多线程环境下补充显式迭代/执行时限检查（不只依赖仅主线程有效的 `SIGALRM`）。
2. **增强 `src/scigraph_rl/env/tools.py` 与 `vlm_client.py`**：
   - `search_nodes`：命中 `TABLE` 节点时在返回片段中附加 `columns=[...]` 与前 2 行预览；当指定 `paper_id` 或 `node_types` 返回 `0` 命中时，给出清晰反馈提示去掉过滤重试（例如提示尝试不带 `paper_id` 或放宽 `node_types`）。*注意：凡工具观察文本改动后，所有工具型基线（`B3`、`B5`、`B4`、`Ours`）必须在新环境下统一重跑评测。*
   - `query_table_python`：执行报错时追加返回 `columns`、`dtypes` 与紧凑 `df.head(3)`，支持多轮自纠。
   - 网络超时兜底：`GraphToolSuite.execute` / `vlm_client.py` 显式捕获 `requests.RequestException` 与 `TimeoutError`，返回结构化 `ok=False` 工具观察，防止单次 VLM 超时拖垮整个 Ray worker。
3. **建立不可伪造的后端 Trajectory 鉴权（P0-3：`verl_tools.py` & `verl_reward_bridge.py`）**：
   - 优先读取经框架内部传递的可信 `extra_info["scigraph_trace"]` / `request_id` 对应 `TrajectoryStore`；
   - **禁止直接信任未签名文本标签**：确认 `verl 0.8.0` `RewardLoopWorker` 可接收 `agent_data.extra_fields["scigraph_trace"]` 后关闭无鉴权文本回退（缺失 trace 时显式计数 `missing_trace_count` 并置 `format_valid=False`）；若跨进程确实需要从工具响应传输 trace，则使用进程环境中的随机密钥（`SCIGRAPH_TRACE_HMAC_KEY`）对工具侧生成的元数据做 **HMAC 签名**并在 `verl_reward_bridge.py` 验签，同时拒绝/剥离任何无合法签名的模型自造文本。
   - 在 `tests/test_reward_fn.py` 增加对抗单测：在 `solution_str` 中伪造 `[SCIGRAPH_TOOL_META:...]` 不得带来任何证据分或成本分收益。
4. **SFT 生成器强制真执行门禁（P0-1：`scripts/generate_sft_trajectories.py`）**：
   - 保持 `_argmax_python` 清洗规则与 `build_sciroute_qa.py` `_is_clean_label` 完全一致且无作用域/转义隐患；
   - 生成每条 SFT 轨迹时强制校验：所有表格工具步必须 **`res.ok == True` 且 `verify_answer(res.meta["result"], gold_answer, answer_type) >= 0.99`** 才允许入库。

### Module B：训练数据扩充与独立补充评测集（零泄漏）
1. **在 28 篇训练论文（`sciroute_train_graph.json`）内扩充训练集（`scripts/build_sciroute_qa.py`）**：
   - 动手前先盘点并记录 28 篇训练论文中可用的真实独立论文对、有效 `L2` 路径数及可用数值表切片数；
   - **扩充真正依赖图关系的 `L2` 训练样本**：放开每对仅 1 张表第 1 个切片的限制，并构造一批**隐去目标表名/中间引用 ID 的图消歧 `L2` 题**（迫使模型先沿 `CITES` 或 `BENCHMARK` hub 寻路定位目标表），目标使训练集中 `L2` 占比从 `4.3%` 提升至 `20%–25%`；
   - **新增 `L1_dual_modal` 训练样本**：针对训练集中“正文中通过 `REFERS_TO` 指向且同论文中有结构化表格+图表报告同一核心指标”的样本，提供可由 `query_table_python`（`0.10`）或 `inspect_figure_vlm`（`1.00`）双模态作答的任务，为成本感知 RL 提供真实策略分支；
   - **开放检索增强（~35% 训练题）**：在问题文本中隐藏 `(arXiv_ID)` 括号提示，保留标题/核心词，训练无 `paper_id` 过滤的通用 `search_nodes` 策略；
   - 上调 `train_sft_coldstart.py` `max_length` 至 `4096`，离线统计并保证各类别（尤其是长 `L2`）编码保留率 `> 98%`。
2. **增设独立扩展评测集（与冻结 69 题并列单列报告，不篡改旧表）**：
   - **真视觉读值与双模态等价测试子集（约 `20–25` 题，严格源自 9 篇未见测试论文）**：直接考察图表曲线/数值读取及“能用 Python 查表就不调 VLM”的选择性路由能力；
   - **`M3SciQA (N=50)` 指标补全**：保留原有 `MRR`/`Recall@k` 保证历史连续性，同时新增 **`reference_only_mrr`**（仅命中被引用支持论文才计分）与 **`joint_paper_recall`**（同时命中 anchor 与 reference）；
   - **`PaperScope (N=40)` 口径严谨化**：明确界定并报告其为受限索引（title + concept hubs）上的多文档检索评测（`paper_recall`, `paper_f1`, `MRR`），不夸大全文 QA。

### Module C：公平受控对比、双初始化验证与 GRPO 分化训练
1. **严格对齐的 Baseline 与纯超参消融（`configs/`）**：
   - **`B4_matched`（`configs/reward_b4_matched.yaml` + `configs/env_config_b4_uniform.yaml`）**：保留与 `Ours` **完全相同**的 `r_ans`、`r_evid`、未访问引用惩罚、`ans_gate_threshold=0.8`、`recall_gate_threshold=0.5`、`w_cost=0.4` 与 `gamma=0.5`，**唯一变量**是将 5 个工具代价全部设为同一常数（`0.25`），构成严谨的 Uniform-Cost 对照；
   - 原 `configs/reward_b4_uniform.yaml` 单独保留，命名明确为 **`B4_simplified（Graph-R1 简化奖励基线）`**（绝不事后把步罚改为 `0`）；
   - **`Ours (gamma=1.5)`**（`configs/reward_ours_gamma15.yaml`）：保持 **`w_cost: 0.4` 与 `gamma=0.5` 完全一致**，只改 `gamma: 1.5`，实现纯粹的成本敏感度消融。
2. **双初始化条件控制实验（避免“人为造废料”质疑）**：
   - **初始化 1（主实验 `B5_clean`）**：使用修复后的全精简/去泄漏轨迹（含 ~35% 开放检索、零冗余 VLM），1 epoch、`lr=1.0e-4` 训练得到干净强基线 `B5_clean`；在其上运行 `B4_matched` 与 `Ours (gamma=0.5)`，检验端到端精度提升与泛化能力；
   - **初始化 2（辅助剪枝实验 `B5_exploratory`）**：使用预先固定配比的双重交叉验证探索轨迹（~30–35% 非图题在调用表格/文本后再对同论文真实相关插图调用一次 `inspect_figure_vlm`），同样从这一起点分别运行 **`B4_matched`**、**`Ours (gamma=0.5)`** 与 **`Ours (gamma=1.5)`**，观察相同探索起点下谁能正确剪掉高成本冗余 VLM。
3. **GRPO 超参传参修复与 MetaX 单卡压测（`scripts/run_grpo_train.sh`）**：
   - 暴露 `KL_COEF="${KL_COEF:-0.0005}"`（修复原第 85 行写死 `0.001` 的问题），设置 `MAX_PROMPT_LEN=2048`、`MAX_RESPONSE_LEN=3072`、`MAX_MODEL_LEN=6144`、`MAX_TURNS=7`（满足 5–6 步跨表+视觉探索+最终回答）；
   - 修复 `train_sft_coldstart.py:152` 最后不足 `grad_accum` 的尾批梯度归一化分母；取消默认指向 smoke 配置，要求显式校验 `TRAIN_FILES`/`TOOL_CONFIG`；
   - **Pre-Flight 2 步压测（`dryrun_p3`）**：针对最坏长 L2 + VLM + 报错自纠 + checkpoint 保存场景在 GPU 2 实测 **整卡 `mx-smi` 显存峰值**（不仅看 actor allocator）、单步耗时与 MetaX LoRA rank 支持；若 `LORA_RANK=32, ROLLOUT_N=6` 逼近 63.5 GiB 上限或单步超 `150s`，优先平稳回退至 `ROLLOUT_N=4, LORA_RANK=24, TOTAL_STEPS=40` 并同步预检 `r24` 兼容性；
   - **真实 RL 过程监控（废除 `max_abs_diff > 1e-4`）**：记录每步 `zero_advantage_group_ratio`、VLM 调用组内方差、工具调用分布、KL、验证集定期评测表现，并对 9 篇测试论文报告**按论文聚类的配对置信区间**及多随机种子验证（至少对主对比 `Ours` vs `B4_matched`）。

### Module D：可核验两阶段综述生成与最终交付
1. **升级 `scripts/run_survey_demo.py` 与 `src/scigraph_rl/survey/synthesizer.py`**：
   - 将工具执行得到的计算结果（`query_table_python`）和视觉观察结论（`inspect_figure_vlm`）实质写入每张 `evidence_cards`，而不仅存路径与片段；
   - 将综述主题扩展至**覆盖全部 9 篇未见测试论文**；
   - 采用两阶段解耦生成：Stage 1 用训练好的 `Ours` 策略搜证并经 `SurveySynthesizer` 过滤产出 `evidence_cards`；Stage 2 严格限定基于 `evidence_cards` 撰写带对比表与溯源引用的正文，并补充自动核验脚本确认文中关键数值与证据卡一致（不以 `filtered_warnings==0` 代替内容正确性检查）。
2. **回归测试与文档收尾**：
   - 新增 Phase 3 核心单元测试（`test_table_sandbox_lambda_scope`、`test_reward_trace_spoof_rejected`、`test_train_subgraph_zero_test_leakage`、`test_tool_error_hints`），运行宿主机全量单测确保全部通过；
   - 产出更新后的 `results/eval_summary.md`、`results/pareto_frontier.{png,svg}`、`results/training_curves.{png,svg}`、`results/demo_survey.{md,bib}` 与 `README_PHASE3.md`。

---

## 四、 分阶段验收门禁（Gates）

1. **P0 门槛（开训前必须 100% 通过）**：
   - `table_sandbox` 单命名空间修复通过单测；`generate_sft_trajectories.py` 所有入库轨迹实现 **100% `res.ok == True` 且表格结果 `verify_answer == 1.0`**；
   - `sciroute_train_graph.json` 开放检索与多跳审计实现 **0/140 测试论文命中**；
   - `verl_reward_bridge` 对抗注入 `[SCIGRAPH_TOOL_META:...]` 造假测试得分增量为 **0**。
2. **训练健康度门槛（Pre-Flight & 过程监控）**：
   - `dryrun_p3` 整卡 `mx-smi` 峰值显存安全低于 `63.5 GiB`，无长度截断/轮次超限/超时崩溃；
   - 保持格式合规率 `format_valid_rate >= 0.95`，RL 期间展现真实工具分布迁移与低零优势比例。
3. **最终实验对比门槛**：
   - **冻结 `SciRoute-MMBench (N=69)`**（同一新版工具下统一重跑所有基线）：`L1_table_argmax >= 0.75`（Phase 2: `0.071`），`L2 >= 0.45`（Phase 2: `0.000`），总体准确率显著超越 Phase 2；
   - **受控成本分化（`Ours` vs `B4_matched`）**：在双初始化与独立真视觉/双模态评测集上，同等奖惩结构下 `Ours` 保持不低于 `B4_matched` 的精度与 Evidence F1，同时显著降低 VLM 调用与总成本，且固定 `w_cost=0.4` 时 `gamma=1.5` VLM 调用 `<= gamma=0.5`；
   - **域外 `M3SciQA (N=50)`**：在补全的 `reference_only_mrr` 与 `joint_paper_recall` 上恢复正向跨论文检索并优于零样本 `B3`。
