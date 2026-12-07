# SciGraph live scientific QA

A real session-based research workspace. Papers are parsed at upload/load time; the trained policy chooses tools and produces answers at request time. There are no prerecorded answers, bundled trajectories, CDN assets, npm packages, or additional application pip dependencies. The application imports the repository's existing scientific stack (including its installed pandas/numpy/networkx dependencies).

## Launch

From the repository root on the host:

```bash
./demo/start_demo.sh
# Optional checkpoint override (host or /workspace path):
POLICY_CKPT=/workspace/checkpoints/qwen2.5-7b-grpo-ours-clean-merged ./demo/start_demo.sh
```

The launcher uses the existing `scigraph-rl-train` container and `/workspace` bind mount. It probes the existing VLM on `:24530` using read-only HTTP, reuses a policy on `:24535` or starts the clean merged Ours checkpoint on **GPU 2**, and runs the web server on **8501** inside the container. Policy serving flags match `results/v2/eval_one_ckpt_v2.sh`, including Hermes tool parsing. GPU 0/VLM and GPU 4/router processes are never managed by this launcher. A reused endpoint's checkpoint cannot be authenticated from the served `policy` alias; verify its owner/configuration if provenance matters.

Keep the launcher terminal open. Ctrl-C stops its app and only the policy it launched. From another terminal:

```bash
./demo/start_demo.sh status
./demo/start_demo.sh stop  # stops only PIDs recorded by this launcher
```

Logs/PID files are under `demo/.runtime/`. The container must already be running. Use `DEMO_PORT=8502` to change the app port. To reuse other model services without starting any GPU process:

```bash
docker exec -it scigraph-rl-train env PYTHONDONTWRITEBYTECODE=1 \
  /opt/conda/bin/python /workspace/demo/server.py \
  --policy-url http://127.0.0.1:24535/v1 --policy-model policy \
  --vlm-url http://127.0.0.1:24530/v1 --vlm-model Qwen2.5-VL-7B-Instruct
```

For a remote host, forward the app port, then open **http://localhost:8501**:

```bash
ssh -N -L 8501:127.0.0.1:8501 USER@SERVER
```

This is a trusted local/SSH demo without authentication; session IDs are browser-scoped bearer capabilities. The default bind is `0.0.0.0` as requested; use `--host 127.0.0.1` when direct network access is unnecessary.

## Use

1. Select sample papers and click **Load sample papers**, or drop PDF, `.tar.gz`/`.tgz`, ZIP, or TEX files. Archive uploads should contain a main TEX entrypoint and its local includes/figures. TEX is parsed as source without executing a TeX engine. Multi-file requests import each file as a separate paper; use an archive for a multi-file paper.
2. Type any scientific question or choose a sample chip. Chips fill the question and select its relevant sample papers; load those selections before asking. Enable **B1_fulltext** for a second answer from flat full-text RAG using the same policy endpoint.
3. Watch real tool calls arrive over SSE. Python code runs in the repository's disposable AST-validated table sandbox. Figure reading attaches actual images to a live 7B VLM request. Missing/offline model services emit errors instead of simulated output.
4. Click graph nodes or answer citations for source paragraphs, table grids/markdown, equation LaTeX, and figure images. Drag/scroll the SVG to pan/zoom; successfully visited nodes glow. Only explicit structural traversal actions highlight edges. Click a figure to enlarge it.
5. Reset clears the session graph and all its files. Workspaces live under `/tmp/scigraph_demo_sessions/<session_id>` and are also cleaned on normal server shutdown. Abnormal termination may leave temporary folders to remove once the server is stopped.

The presets are checked against actual local folders. The five selected papers are disjoint from `sciroute_train_graph.json`. **`2402.18571` is Directional Preference Alignment, not RouterBench** in the available source corpus; the UI labels it accurately and uses its validation-reward figure. Cross-paper comparison uses Search-R1 and Router-R1. The graph uses the real `LatexGraphBuilder`, `HybridNodeRetriever`, and paper-local macro expansion. B1 uses the actual repository interface `FlatTextRAGBaseline(fulltext=True, top_k=6)` across all text-bearing scientific node types.

## Verification and limits

The prompt, five OpenAI tool schemas, Hermes fallback parsing, 1,800-character policy observations, cost accounting, and final tagged-answer parsing match evaluation. At most seven exploration turns/tool steps are allowed, followed by the evaluation's forced final response without tools if exhausted. Usage is server-reported policy **plus VLM** tokens, with `null` when any request omits usage; RAG tokens are reported separately. Costs/call counts follow evaluation, including failed attempts.

HMAC-SHA256 signs the authoritative cumulative tool trace with the same canonical payload/envelope as `rl/verl_tools.py`. Each ask gets a fresh in-memory secret and request ID; no global environment key is changed. The final SSE event includes the envelope, signature prefix, and backend verification result. A signature proves tool-trace integrity, not scientific correctness or citation validity: unvisited citations are reported separately. Secrets never leave the backend and are discarded after the request; this is not a public third-party signature service.

**Optional PyMuPDF:** health exposes availability. In the inspected environment, `fitz` is absent from host Python and both `/opt/conda/bin/python` and `/usr/bin/python3` inside `scigraph-rl-train`. LaTeX parsing, PNG/JPEG evidence, table tools and QA remain usable. PDF uploads and PDF figure rendering return a clear error until an environment with PyMuPDF is provided; the launcher does not install anything. With PyMuPDF, PDF pages become explicitly labeled full-page figure evidence. It does not infer table grids or equation structure from arbitrary raster PDFs. The existing LaTeX builder also supports a limited subset of table environments; raw source remains available when a structured grid is absent. PyMuPDF attempts PDF/EPS rendering; unsupported EPS requires a PDF/PNG counterpart.

Tests use local mock OpenAI endpoints, the real graph/parser/sandbox/RAG implementation, and a deterministic renderer injection when PyMuPDF is absent. The actual PDF decoding test skips explicitly in that case. No GPUs are needed:

```bash
export PYTHONDONTWRITEBYTECODE=1
node --check demo/static/app.js
PYTHONPATH=/home/metax/agent/src python3 -m unittest tests/test_live_demo.py -v
PYTHONPATH=/home/metax/agent/src python3 -m unittest discover -s tests -v
```

The frozen-file checks use the eight pre-change SHA-256 digests in `tests/live_demo_frozen_sha256.json`. Full verification output is in `demo/verification.txt`; `demo/removed_files.json` records the replaced showcase files. Browser visual QA and real model inference require the corresponding browser/runtime services and are reported separately from deterministic test results.
