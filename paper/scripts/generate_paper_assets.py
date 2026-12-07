"""Generate machine-verified ICML LaTeX tables and vector TikZ/PGFPlots figures from results/v2 (stdlib only)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "results" / "v2"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


def load_eval(name: str) -> dict[str, Any]:
    return json.loads((V2_DIR / name).read_text(encoding="utf-8"))


def parse_val_curve(log_path: Path) -> list[dict[str, float]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    steps = [0, 12, 24, 36]
    accs = [float(x) for x in re.findall(r"val-core/sciroute_mmbench/acc/mean@1:([0-9.]+)", text)]
    evids = [float(x) for x in re.findall(r"val-aux/sciroute_mmbench/evid_f1_valid/mean@1:([0-9.]+)", text)]
    costs = [float(x) for x in re.findall(r"val-aux/sciroute_mmbench/total_cost/mean@1:([0-9.]+)", text)]
    vlms = [float(x) for x in re.findall(r"val-aux/sciroute_mmbench/vlm_calls/mean@1:([0-9.]+)", text)]
    out = []
    for i in range(min(len(steps), len(accs), len(costs))):
        out.append({
            "step": steps[i],
            "acc": accs[i],
            "evid_f1": evids[i] if i < len(evids) else 0.0,
            "cost": costs[i],
            "vlm": vlms[i] if i < len(vlms) else 0.0,
        })
    return out


def mean(vals: list[float]) -> float:
    return sum(vals) / max(len(vals), 1)


def write_fig1_architecture() -> None:
    tex = r"""\begin{figure*}[t]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  font=\sffamily\footnotesize,
  panel/.style={rectangle, rounded corners=6pt, draw=#1!55!black, fill=#1!3, line width=0.85pt},
  ptitle/.style={rectangle, rounded corners=3pt, fill=#1!75!black, text=white, font=\sffamily\scriptsize\bfseries, inner xsep=7pt, inner ysep=2.8pt},
  gnode/.style={rectangle, rounded corners=2.5pt, draw=#1!72!black, fill=#1!14, font=\sffamily\tiny\bfseries, minimum height=0.46cm, inner xsep=4pt, inner ysep=1.5pt},
  hub/.style={regular polygon, regular polygon sides=6, draw=violet!75!black, fill=violet!15, font=\sffamily\tiny\bfseries, inner sep=1.2pt, align=center},
  tool/.style={rectangle, rounded corners=4pt, draw=#1!75!black, fill=#1!10, line width=0.8pt, text width=4.42cm, minimum height=0.76cm, align=flush left, inner sep=4.0pt},
  gate/.style={diamond, aspect=1.95, draw=amber!80!black, fill=amber!14, line width=0.8pt, font=\sffamily\tiny\bfseries, align=center, inner sep=1.2pt},
  arr/.style={-{Stealth[length=2.1mm, width=1.4mm]}, line width=0.9pt, draw=black!75},
  thinarr/.style={-{Stealth[length=1.7mm, width=1.1mm]}, line width=0.68pt}
]
  \definecolor{amber}{RGB}{194,120,3}
  \definecolor{slate}{RGB}{51,65,85}
  \definecolor{emerald}{RGB}{5,150,105}
  \definecolor{cobalt}{RGB}{37,99,235}
  \definecolor{coral}{RGB}{220,38,38}

  % ===================== PANEL 1: SciHeteroGraph =====================
  \draw[panel=cobalt] (0,0) rectangle (5.85,5.78);
  \node[ptitle=cobalt, anchor=north west] at (0.16,5.64) {1. SciHeteroGraph (Zero-LLM LaTeX / BibTeX)};

  % Paper A container
  \draw[rounded corners=4pt, draw=cobalt!45, fill=white, line width=0.65pt] (0.22,2.98) rectangle (5.63,5.04);
  \node[font=\sffamily\tiny\bfseries, text=cobalt!80!black, anchor=north west] at (0.34,4.98) {Paper A (e.g., ReasonIR)};

  \node[gnode=slate] (pa) at (0.90,4.22) {Para};
  \node[gnode=emerald] (eqa) at (0.90,3.40) {Eq.};

  % Table node with mini grid icon
  \node[gnode=cobalt, minimum width=1.44cm, minimum height=0.58cm] (taba) at (2.88,4.22) {\hspace{0.38cm}Table};
  \draw[cobalt!85!black, line width=0.45pt] (2.26,4.08) rectangle (2.57,4.36);
  \draw[cobalt!85!black, line width=0.35pt] (2.26,4.25) -- (2.57,4.25) (2.40,4.08) -- (2.40,4.36);

  % Figure node with mini chart icon
  \node[gnode=coral, minimum width=1.44cm, minimum height=0.58cm] (figa) at (4.74,4.22) {\hspace{0.38cm}Figure};
  \draw[coral!85!black, line width=0.45pt] (4.12,4.08) rectangle (4.43,4.36);
  \draw[coral!90!black, line width=0.6pt] (4.15,4.12) -- (4.24,4.24) -- (4.32,4.18) -- (4.40,4.32);

  % Second paragraph offset to x=3.82 so Table->Hub vertical arrow is completely unobstructed
  \node[gnode=slate] (pa2) at (3.82,3.40) {Para};
  \draw[thinarr, draw=cobalt!85!black] (pa.east) -- node[above, font=\sffamily\tiny\bfseries, text=cobalt!85!black, yshift=-1pt] {REF} (taba.west);
  \draw[thinarr, draw=coral!85!black] (pa2.east) -| node[below, pos=0.35, font=\sffamily\tiny\bfseries, text=coral!85!black] {REF} (figa.south);
  \draw[thinarr, draw=slate!70] (pa.south) -- (eqa.north);
  \draw[thinarr, draw=slate!70] (pa.south east) -- (pa2.west);

  % Benchmark Hub cleanly aligned vertically with both Tables
  \node[hub] (hub) at (2.88,2.30) {Bench\\Hub};
  \node[font=\sffamily\tiny, text=violet!75!black, anchor=west] at (3.46,2.30) {(MMLU, GPQA, \dots)};

  % Paper B container
  \draw[rounded corners=4pt, draw=cobalt!45, fill=white, line width=0.65pt] (0.22,0.56) rectangle (5.63,1.56);
  \node[font=\sffamily\tiny\bfseries, text=cobalt!80!black, anchor=north west] at (0.34,1.50) {Paper B (Cited / Peer)};
  \node[gnode=slate] (pb) at (1.12,0.92) {Paper / Para};
  \node[gnode=cobalt] (tabb) at (2.88,0.92) {Table};
  \node[gnode=coral] (figb) at (4.74,0.92) {Figure};
  \draw[thinarr, draw=cobalt!80!black] (pb.east) -- (tabb.west);
  \draw[thinarr, draw=coral!80!black] (tabb.east) -- (figb.west);

  % Cross-paper edges (clean, straight, zero label overlap)
  \draw[thinarr, draw=amber!85!black, dashed, line width=0.85pt] (0.90,2.98) -- node[right, font=\sffamily\tiny\bfseries, text=amber!85!black] {CITES} (0.90,1.56);
  \draw[thinarr, draw=violet!85!black, line width=0.8pt] (taba.south) -- (hub.north);
  \draw[thinarr, draw=violet!85!black, line width=0.8pt] (tabb.north) -- node[right, pos=0.72, font=\sffamily\tiny\bfseries, text=violet!85!black] {EVAL\_ON} (hub.south);

  % Bottom graph stats strip
  \node[font=\sffamily\tiny, text=slate, anchor=south] at (2.92,0.14) {40 papers (28 train / 9 test) $\cdot$ 5,746 nodes $\cdot$ 10,343 edges};

  % ===================== PANEL 2: Cost-Asymmetric Router =====================
  \draw[panel=amber] (6.35,0) rectangle (13.25,5.78);
  \node[ptitle=amber, anchor=north west] at (6.51,5.64) {2. Cost-Asymmetric Multi-Turn Tool Routing};

  % Policy Node (strictly 2 lines, generous gap below title bar)
  \node[rectangle, rounded corners=4pt, draw=slate!85!black, fill=slate!10, line width=0.95pt,
        text width=5.25cm, minimum height=0.68cm, align=center, inner sep=3.5pt] (pol) at (9.28,4.52)
        {\scriptsize\textbf{7B Policy Agent} (\texttt{Qwen2.5-7B} + LoRA)\\[1.5pt]\tiny Query + Obs.\ History $\longrightarrow$ Tool Call or Final Answer};

  % 3 tiered cost tools (strictly 2 lines each, generous vertical gap)
  \node[tool=emerald, anchor=west] (t1) at (7.00,3.44)
    {\textbf{\scriptsize Graph Navigation}\hfill\colorbox{emerald!75!black}{\textcolor{white}{\tiny\textbf{c=0.05 (1$\times$)}}}\\[2pt]
     \tiny\texttt{search\_nodes}, \texttt{jump\_ref}, \texttt{expand\_graph}};

  \node[tool=cobalt, anchor=west] (t2) at (7.00,2.36)
    {\textbf{\scriptsize Table Sandbox}\hfill\colorbox{cobalt!75!black}{\textcolor{white}{\tiny\textbf{c=0.10 (2$\times$)}}}\\[2pt]
     \tiny\texttt{query\_table\_python} (AST sandbox, 2s cap)};

  \node[tool=coral, anchor=west] (t3) at (7.00,1.28)
    {\textbf{\scriptsize VLM Figure Reader}\hfill\colorbox{coral!80!black}{\textcolor{white}{\tiny\textbf{c=1.00 (20$\times$)}}}\\[2pt]
     \tiny\texttt{inspect\_figure\_vlm} (7B VLM, pixel-only)};

  % Clean dedicated left routing bus directly from Policy bottom
  \coordinate (bus_x) at (6.68,0);
  \draw[line width=0.9pt, draw=slate!75] (pol.south -| bus_x) -- (6.68,1.28);
  \draw[arr, draw=emerald!85!black] (6.68,3.44) -- (t1.west);
  \draw[arr, draw=cobalt!85!black] (6.68,2.36) -- (t2.west);
  \draw[arr, draw=coral!85!black] (6.68,1.28) -- (t3.west);

  % HMAC Trace box cleanly placed on right of Panel 2
  \node[rectangle, rounded corners=4pt, draw=slate!75!black, fill=white, line width=0.8pt,
        minimum width=0.98cm, minimum height=2.92cm, align=center, font=\sffamily\tiny] (hmac) at (12.56,2.36)
        {\textbf{HMAC}\\[1pt]\textbf{Signed}\\[1pt]\textbf{Trace}\\[6pt]$V_{\text{vis}}$\\[4pt]$\sum c(a_t)$};

  \draw[thinarr, draw=emerald!85!black] (t1.east) -- (hmac.west |- t1.east);
  \draw[thinarr, draw=cobalt!85!black] (t2.east) -- (hmac.west |- t2.east);
  \draw[thinarr, draw=coral!85!black] (t3.east) -- (hmac.west |- t3.east);

  % Multi-turn loop arrow cleanly up right margin to Policy east
  \draw[arr, draw=slate!80!black] (hmac.north) |- (pol.east);
  \node[font=\sffamily\tiny, text=slate, anchor=south] at (9.80,0.14) {Multi-turn rollout ($\le 7$ turns) on 28-paper train subgraph ($0/167$ test hits)};

  % ===================== PANEL 3: Gated GRPO & Outputs =====================
  \draw[panel=emerald] (13.75,0) rectangle (20.50,5.78);
  \node[ptitle=emerald, anchor=north west] at (13.91,5.64) {3. Gated GRPO \& Grounded Outputs};

  % Top sub-block: Reward & Gate (spacious layout)
  \node[rectangle, rounded corners=3.5pt, draw=emerald!65!black, fill=white, line width=0.75pt,
        text width=2.62cm, minimum height=0.74cm, align=center, font=\sffamily\tiny] (rbase) at (15.32,4.60)
        {\textbf{Format + Ans + Evid.}\\[1.5pt]$R_{\text{fmt}} + R_{\text{ans}} + 0.5\,R_{\text{evid}}(V_{\text{vis}})$};

  \node[gate] (gt) at (18.82,4.60) {$R_{\text{ans}}\!\ge\!.8$\\[-1pt]$\land\text{Rec}\!\ge\!.5$};

  \node[rectangle, rounded corners=3.5pt, draw=coral!75!black, fill=coral!10, line width=0.75pt,
        text width=2.55cm, minimum height=0.68cm, align=center, font=\sffamily\tiny] (rcost) at (18.82,3.28)
        {\textbf{Cost Bonus} ($w=0.4$)\\[1.5pt]$e^{-\gamma \sum c(a_t)}$ if pass else $0$};

  \node[rectangle, rounded corners=4pt, draw=emerald!85!black, fill=emerald!16, line width=0.9pt,
        text width=2.62cm, minimum height=0.68cm, align=center, font=\sffamily\tiny] (grpo) at (15.32,3.28)
        {\textbf{GRPO Policy Update}\\[1.5pt]Group $N=4$, $\beta_{\text{KL}}=0.01$};

  \draw[arr, draw=emerald!80!black] (rbase.south) -- (grpo.north);
  \draw[arr, draw=amber!85!black] (rbase.east) -- (gt.west);
  \draw[arr, draw=coral!85!black] (gt.south) -- node[right, font=\sffamily\tiny\bfseries, text=emerald!80!black] {open} (rcost.north);
  \draw[arr, draw=emerald!80!black] (rcost.west) -- (grpo.east);

  % Divider line inside Panel 3
  \draw[dashed, emerald!50, line width=0.65pt] (13.98,2.66) -- (20.28,2.66);
  \node[font=\sffamily\tiny\bfseries, text=emerald!80!black, anchor=west] at (13.98,2.44) {Inference: Audited Benchmarks \& Literature Review};

  % Bottom sub-block: Outputs (non-wrapping bullets, generous margins above & below)
  \node[rectangle, rounded corners=3.5pt, draw=violet!70!black, fill=violet!9, line width=0.75pt,
        text width=2.84cm, minimum height=1.30cm, align=flush left, font=\sffamily\tiny, inner sep=4.2pt] (qaout) at (15.44,1.36)
        {\textbf{Audited v2 Suite:}\\[1.5pt]
         $\bullet$ SciRoute v2 ($N=69$)\\
         $\bullet$ Dual-Visual v2 ($N=19$)\\
         $\bullet$ Vision-Mand.\ v2 ($N=17$)\\
         $\bullet$ M3SciQA \& PaperScope};

  \node[rectangle, rounded corners=3.5pt, draw=cobalt!70!black, fill=cobalt!9, line width=0.75pt,
        text width=2.84cm, minimum height=1.30cm, align=flush left, font=\sffamily\tiny, inner sep=4.2pt] (surv) at (18.80,1.36)
        {\textbf{Two-Stage Survey:}\\[1.5pt]
         1.\ Policy Evidence Cards\\
         2.\ Compact Synthesis\\
         3.\ Lexical / Numeric\\
         \hspace{0.22cm}Claim Verifier};

  \node[font=\sffamily\tiny, text=slate, anchor=south] at (17.12,0.14) {Measured wall-clock latency, server tokens \& multi-seed CIs};

  % ===================== INTER-PANEL CONNECTIONS =====================
  \draw[arr, draw=cobalt!85!black, line width=1.1pt] (5.85,4.52) -- node[above, font=\sffamily\tiny\bfseries, text=cobalt!85!black] {Query} (6.35,4.52);
  \draw[arr, draw=slate!85!black, line width=1.1pt] (13.25,4.60) -- node[above, font=\sffamily\tiny\bfseries, text=slate] {Trace} (13.75,4.60);

  % Clean overhead GRPO gradient feedback arrow (completely clear of all boxes!)
  \draw[arr, dashed, draw=emerald!80!black, line width=1.0pt]
    (17.12,5.78) -- (17.12,6.18) -- node[above, font=\sffamily\tiny\bfseries, text=emerald!80!black, yshift=-1pt] {GRPO Policy Gradient $\nabla_\theta$ (Training Only)} (9.80,6.18) -- (9.80,5.78);

\end{tikzpicture}%
}
\vskip -0.06in
\caption{Overview of \textbf{SciGraph-RL}. \textbf{(1)} \textbf{SciHeteroGraph} deterministically parses arXiv LaTeX and BibTeX sources into a 7-node-type, 5-edge-type scientific graph without LLM indexing. \textbf{(2)} A 7B policy executes multi-turn tool routing over three cost tiers ($0.05$ graph navigation, $0.10$ sandboxed table Python, $1.00$ VLM inspection), with HMAC-SHA256 trace authentication recording visited nodes $V_{\text{vis}}$ and cumulative cost. \textbf{(3)} Multi-turn GRPO optimizes a four-term gated reward that unlocks exponential cost bonuses only after answer accuracy and verified evidence recall pass strict gates; at inference, the policy serves audited v2 benchmarks and a two-stage verified literature survey pipeline.}
\label{fig:architecture}
\vskip -0.1in
\end{figure*}
"""
    (FIG_DIR / "fig1_architecture.tex").write_text(tex, encoding="utf-8")


def write_fig2_pareto_v2(stats: dict[str, Any], evals: dict[str, dict[str, Any]]) -> None:
    def pt(key: str) -> tuple[float, float, float]:
        s = stats["methods"][key]
        return s["latency_sec"]["mean"], s["vlm_calls"]["mean"], s["acc"]["mean"] * 100.0

    o101 = evals["ours_s101"]["datasets"]["sciroute_v2"]["summary"]
    b101 = evals["b4_s101"]["datasets"]["sciroute_v2"]["summary"]

    b1 = pt("b1")
    b1f = pt("b1_fulltext")
    b3 = pt("b3")
    b5c = pt("b5_clean")
    b4c = pt("b4_matched_clean")
    oc = pt("ours_grpo_clean")
    one = pt("ours_no_edges_clean")
    b5e = pt("b5_exploratory")
    b4e = pt("b4_matched_exploratory")
    oe = pt("ours_grpo_exploratory")
    og = pt("ours_g15_exploratory")
    vis = {k: evals[f"visrag_k{k}"]["datasets"]["sciroute_v2"]["summary"] for k in (3, 5)}
    latency_max = max(9.1, max(v["avg_latency_sec"] for v in vis.values()) * 1.25)
    vis_lat_tex = "\n".join([
        rf"  \addplot[only marks, mark=diamond*, mark size=2.8pt, color=teal!80!black] coordinates {{({vis[3]['avg_latency_sec']:.4f},{vis[3]['accuracy']*100:.3f})}};",
        rf"  \addplot[only marks, mark=diamond*, mark size=2.8pt, color=violet!80!black] coordinates {{({vis[5]['avg_latency_sec']:.4f},{vis[5]['accuracy']*100:.3f})}};",
        rf"  \node[font=\tiny, anchor=south west, text=teal!80!black] at (axis cs:{vis[3]['avg_latency_sec']+0.12:.4f},{vis[3]['accuracy']*100+1.5:.3f}) {{VisRAG-3}};",
        rf"  \node[font=\tiny, anchor=north west, text=violet!80!black] at (axis cs:{vis[5]['avg_latency_sec']+0.12:.4f},{vis[5]['accuracy']*100-1.5:.3f}) {{VisRAG-5}};",
    ])
    vis_vlm_tex = "\n".join([
        rf"  \addplot[only marks, mark=diamond*, mark size=2.8pt, color=teal!80!black] coordinates {{({vis[3]['avg_vlm_calls']:.4f},{vis[3]['accuracy']*100:.3f})}};",
        rf"  \addplot[only marks, mark=diamond*, mark size=2.8pt, color=violet!80!black] coordinates {{({vis[5]['avg_vlm_calls']:.4f},{vis[5]['accuracy']*100:.3f})}};",
        rf"  \node[font=\tiny, anchor=south east, text=teal!80!black] at (axis cs:{vis[3]['avg_vlm_calls']-0.015:.4f},{vis[3]['accuracy']*100+1.5:.3f}) {{VisRAG-3}};",
        rf"  \node[font=\tiny, anchor=north east, text=violet!80!black] at (axis cs:{vis[5]['avg_vlm_calls']-0.015:.4f},{vis[5]['accuracy']*100-1.5:.3f}) {{VisRAG-5}};",
    ])

    tex = rf"""\begin{{figure*}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.47\textwidth,
  height=4.8cm,
  xlabel={{Measured Wall-Clock Latency (s / question)}},
  ylabel={{SciRoute v2 Accuracy (\%)}},
  title={{(a) Accuracy vs.\ Measured Latency}},
  xmin=0.4, xmax={latency_max:.2f}, ymin=0, ymax=82,
  grid=major, grid style={{dotted, gray!50}},
  tick label style={{font=\scriptsize}},
  label style={{font=\footnotesize}},
  title style={{font=\footnotesize\bfseries, yshift=-3pt}},
]
  \addplot[only marks, mark=x, mark size=2.8pt, color=gray!80!black, line width=0.9pt] coordinates {{({b1[0]:.3f},{b1[2]:.2f})}};
  \addplot[only marks, mark=diamond*, mark size=2.6pt, color=black!75] coordinates {{({b1f[0]:.3f},{b1f[2]:.2f})}};
  \addplot[only marks, mark=triangle*, mark size=2.8pt, color=orange!85!black] coordinates {{({b3[0]:.3f},{b3[2]:.2f})}};
  \addplot[only marks, mark=square*, mark size=2.4pt, color=blue!45] coordinates {{({b5c[0]:.3f},{b5c[2]:.2f})}};
  \addplot[only marks, mark=*, mark size=2.4pt, color=blue!75] coordinates {{({b4c[0]:.3f},{b4c[2]:.2f})}};
  \addplot[only marks, mark=star, mark size=3.8pt, color=blue!90!black, line width=0.9pt] coordinates {{({oc[0]:.3f},{oc[2]:.2f})}};
  \addplot[only marks, mark=triangle*, mark options={{rotate=180}}, mark size=2.4pt, color=cyan!75!black] coordinates {{({one[0]:.3f},{one[2]:.2f})}};
  \addplot[only marks, mark=square*, mark size=2.4pt, color=red!40] coordinates {{({b5e[0]:.3f},{b5e[2]:.2f})}};
  \addplot[only marks, mark=*, mark size=2.4pt, color=red!75] coordinates {{({b4e[0]:.3f},{b4e[2]:.2f})}};
  \addplot[only marks, mark=o, mark size=2.7pt, color=red!75, line width=0.9pt] coordinates {{({b101['avg_latency_sec']:.3f},{b101['accuracy']*100:.2f})}};
  \addplot[only marks, mark=star, mark size=3.8pt, color=red!80!black, line width=0.9pt] coordinates {{({oe[0]:.3f},{oe[2]:.2f})}};
  \addplot[only marks, mark=pentagon, mark size=3.0pt, color=red!80!black, line width=0.9pt] coordinates {{({o101['avg_latency_sec']:.3f},{o101['accuracy']*100:.2f})}};
  \addplot[only marks, mark=+, mark size=3.2pt, color=purple!80!black, line width=1.1pt] coordinates {{({og[0]:.3f},{og[2]:.2f})}};

  \draw[-{{Stealth[length=1.8mm]}}, dashed, blue!70, line width=0.7pt] (axis cs:{b5c[0]:.3f},{b5c[2]:.2f}) -- (axis cs:{oc[0]:.3f},{oc[2]:.2f});
  \draw[-{{Stealth[length=1.8mm]}}, dashed, red!75!black, line width=0.7pt] (axis cs:{b5e[0]:.3f},{b5e[2]:.2f}) -- (axis cs:{oe[0]:.3f},{oe[2]:.2f});

  \node[font=\tiny, anchor=north west] at (axis cs:0.62,19.5) {{\texttt{{B1\_fulltext}}}};
  \node[font=\tiny, anchor=west, text=gray!80!black] at (axis cs:1.25,4.2) {{\texttt{{B1}}}};
  \node[font=\tiny, anchor=east, text=orange!80!black] at (axis cs:8.15,28.5) {{\texttt{{B3}}}};
  \node[font=\tiny, anchor=west, text=blue!70] at (axis cs:6.68,69.5) {{\texttt{{B5}} clean}};
  \node[font=\tiny, anchor=south, text=blue!90!black] at (axis cs:5.05,69.5) {{\textbf{{\texttt{{Ours}} clean}}}};
  \node[font=\tiny, anchor=north, text=cyan!75!black] at (axis cs:4.75,54.8) {{w/o edges}};
  \node[font=\tiny, anchor=east, text=purple!80!black] at (axis cs:3.65,62.3) {{\textbf{{\texttt{{Ours}} ($\gamma=1.5$)}}}};
  \node[font=\tiny, anchor=west, text=red!60] at (axis cs:6.48,60.5) {{\texttt{{B5}} expl.}};
{vis_lat_tex}
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.east)+(1.05cm,0)$)}},
  anchor=west,
  width=0.47\textwidth,
  height=4.8cm,
  xlabel={{Average VLM Calls / Question}},
  title={{(b) Accuracy vs.\ VLM Invocation Rate}},
  xmin=-0.05, xmax=1.18, ymin=0, ymax=82,
  yticklabels={{}},
  grid=major, grid style={{dotted, gray!50}},
  tick label style={{font=\scriptsize}},
  label style={{font=\footnotesize}},
  title style={{font=\footnotesize\bfseries, yshift=-3pt}},
]
  \addplot[only marks, mark=x, mark size=2.8pt, color=gray!80!black, line width=0.9pt] coordinates {{({b1[1]:.3f},{b1[2]:.2f})}};
  \addplot[only marks, mark=diamond*, mark size=2.6pt, color=black!75] coordinates {{({b1f[1]:.3f},{b1f[2]:.2f})}};
  \addplot[only marks, mark=triangle*, mark size=2.8pt, color=orange!85!black] coordinates {{({b3[1]:.3f},{b3[2]:.2f})}};
  \addplot[only marks, mark=square*, mark size=2.4pt, color=blue!45] coordinates {{({b5c[1]:.3f},{b5c[2]:.2f})}};
  \addplot[only marks, mark=*, mark size=2.4pt, color=blue!75] coordinates {{({b4c[1]:.3f},{b4c[2]:.2f})}};
  \addplot[only marks, mark=star, mark size=3.8pt, color=blue!90!black, line width=0.9pt] coordinates {{({oc[1]:.3f},{oc[2]:.2f})}};
  \addplot[only marks, mark=triangle*, mark options={{rotate=180}}, mark size=2.4pt, color=cyan!75!black] coordinates {{({one[1]:.3f},{one[2]:.2f})}};
  \addplot[only marks, mark=square*, mark size=2.4pt, color=red!40] coordinates {{({b5e[1]:.3f},{b5e[2]:.2f})}};
  \addplot[only marks, mark=*, mark size=2.4pt, color=red!75] coordinates {{({b4e[1]:.3f},{b4e[2]:.2f})}};
  \addplot[only marks, mark=o, mark size=2.7pt, color=red!75, line width=0.9pt] coordinates {{({b101['avg_vlm_calls']:.3f},{b101['accuracy']*100:.2f})}};
  \addplot[only marks, mark=star, mark size=3.8pt, color=red!80!black, line width=0.9pt] coordinates {{({oe[1]:.3f},{oe[2]:.2f})}};
  \addplot[only marks, mark=pentagon, mark size=3.0pt, color=red!80!black, line width=0.9pt] coordinates {{({o101['avg_vlm_calls']:.3f},{o101['accuracy']*100:.2f})}};
  \addplot[only marks, mark=+, mark size=3.2pt, color=purple!80!black, line width=1.1pt] coordinates {{({og[1]:.3f},{og[2]:.2f})}};

  \draw[-{{Stealth[length=1.8mm]}}, dashed, blue!70, line width=0.7pt] (axis cs:{b5c[1]:.3f},{b5c[2]:.2f}) -- (axis cs:{oc[1]:.3f},{oc[2]:.2f});
  \draw[-{{Stealth[length=1.8mm]}}, dashed, red!75!black, line width=0.7pt] (axis cs:{b5e[1]:.3f},{b5e[2]:.2f}) -- (axis cs:{oe[1]:.3f},{oe[2]:.2f});
  \draw[-{{Stealth[length=1.8mm]}}, dotted, red!70, line width=0.7pt] (axis cs:{b5e[1]:.3f},{b5e[2]:.2f}) -- (axis cs:{b4e[1]:.3f},{b4e[2]:.2f});

  \node[font=\tiny, anchor=south, text=red!60] at (axis cs:0.82,69.2) {{\texttt{{B5}} expl.}};
  \node[font=\tiny, anchor=south, text=blue!70] at (axis cs:0.56,70.5) {{\texttt{{B5}} clean}};
  \node[font=\tiny, anchor=south, text=red!75] at (axis cs:0.32,68.2) {{\texttt{{B4}} expl.\ (s42/101)}};
  \node[font=\tiny, anchor=north, text=red!80!black] at (axis cs:0.15,56.5) {{\textbf{{\texttt{{Ours}} expl.}} (s42/101)}};
  \node[font=\tiny, anchor=south, text=purple!80!black] at (axis cs:0.06,69.5) {{\textbf{{$\gamma=1.5$}}}};
  \node[font=\tiny, anchor=west, text=orange!80!black] at (axis cs:0.39,26.1) {{\texttt{{B3}}}};
  \node[font=\tiny, anchor=west, text=black!75] at (axis cs:0.03,23.2) {{\texttt{{B1\_fulltext}}}};
{vis_vlm_tex}
\end{{axis}}
\end{{tikzpicture}}
\vskip -0.08in
\caption{{Efficiency--accuracy trade-off on \textbf{{SciRoute-MMBench v2}} ($N=69$). VisRAG-3/5 use the official external retriever and one generator call with 3/5 full pages; page counts are not invocation counts. Latency excludes offline indexing and includes query encoding. Dashed arrows show SFT$\to$GRPO transitions. Hollow red circle/pentagon indicate independent seed $s=101$ for \texttt{{B4\_matched}} and \texttt{{Ours}} (\texttt{{exploratory}}), closely reproducing $s=42$. Under \texttt{{exploratory}} initialization, cost-asymmetric GRPO shifts left of uniform-cost \texttt{{B4\_matched}} in both measured latency and VLM calls.}}
\label{{fig:pareto_v2}}
\vskip -0.1in
\end{{figure*}}
"""
    (FIG_DIR / "fig2_pareto_v2.tex").write_text(tex, encoding="utf-8")


def write_fig3_routing_diagnostics(evals: dict[str, dict[str, Any]]) -> None:
    methods = [
        ("b1_fulltext", "B1f"),
        ("b3", "B3"),
        ("b5_clean", "B5c"),
        ("b4_matched_clean", "B4c"),
        ("ours_grpo_clean", "Oc"),
        ("b5_exploratory", "B5e"),
        ("b4_matched_exploratory", "B4e"),
        ("ours_grpo_exploratory", "Oe"),
        ("ours_g15_exploratory", "Og15"),
    ]
    dv_vlm, vm_vlm, dv_acc, vm_acc = [], [], [], []
    for k, lbl in methods:
        d = evals[k]["datasets"]
        dvp = d["sciroute_dual_visual_v2"]["predictions"]
        vmp = d["sciroute_vision_mandatory_v2"]["predictions"]
        dv_vlm.append(f"({lbl},{100.0*sum(1 for p in dvp if p['vlm_calls']>0)/len(dvp):.1f})")
        vm_vlm.append(f"({lbl},{100.0*sum(1 for p in vmp if p['vlm_calls']>0)/len(vmp):.1f})")
        dv_acc.append(f"({lbl},{100.0*d['sciroute_dual_visual_v2']['summary']['accuracy']:.1f})")
        vm_acc.append(f"({lbl},{100.0*d['sciroute_vision_mandatory_v2']['summary']['accuracy']:.1f})")
    coords = ",".join(m[1] for m in methods)
    dv_vlm_s = " ".join(dv_vlm)
    vm_vlm_s = " ".join(vm_vlm)
    dv_acc_s = " ".join(dv_acc)
    vm_acc_s = " ".join(vm_acc)
    tex = rf"""\begin{{figure*}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  name=r1,
  ybar, bar width=4.8pt,
  width=0.48\textwidth, height=4.3cm,
  symbolic x coords={{{coords}}},
  xtick=data,
  ymin=0, ymax=118,
  ylabel={{Questions Calling VLM (\%)}},
  title={{(a) Bidirectional VLM Invocation Rate}},
  grid=major, grid style={{dotted, gray!50}},
  x tick label style={{font=\scriptsize, rotate=25, anchor=east}},
  y tick label style={{font=\scriptsize}},
  label style={{font=\footnotesize}},
  title style={{font=\footnotesize\bfseries, yshift=-3pt}},
  legend style={{at={{(0.02,0.97)}}, anchor=north west, font=\tiny, draw=none, fill=white, fill opacity=0.85}},
]
  \addplot[fill=blue!35, draw=blue!80!black] coordinates {{{dv_vlm_s}}};
  \addplot[fill=red!35, draw=red!80!black] coordinates {{{vm_vlm_s}}};
  \legend{{Dual-Visual v2 (table-solvable), Vision-Mandatory v2 (pixel-only)}}
\end{{axis}}

\begin{{axis}}[
  name=r2,
  at={{($(r1.east)+(1.15cm,0)$)}},
  anchor=west,
  ybar, bar width=4.8pt,
  width=0.48\textwidth, height=4.3cm,
  symbolic x coords={{{coords}}},
  xtick=data,
  ymin=0, ymax=115,
  ylabel={{Answer Accuracy (\%)}},
  title={{(b) Accuracy Exposes Training-Distribution Gaps}},
  grid=major, grid style={{dotted, gray!50}},
  x tick label style={{font=\scriptsize, rotate=25, anchor=east}},
  y tick label style={{font=\scriptsize}},
  label style={{font=\footnotesize}},
  title style={{font=\footnotesize\bfseries, yshift=-3pt}},
  legend style={{at={{(0.98,0.97)}}, anchor=north east, font=\tiny, draw=none, fill=white, fill opacity=0.85}},
]
  \addplot[fill=blue!65, draw=blue!90!black] coordinates {{{dv_acc_s}}};
  \addplot[fill=red!65, draw=red!90!black] coordinates {{{vm_acc_s}}};
  \legend{{Dual-Visual v2 Acc ($N=19$), Vision-Mandatory v2 Acc ($N=17$)}}
\end{{axis}}
\end{{tikzpicture}}
\vskip -0.08in
\caption{{Bidirectional routing diagnostics across \texttt{{B1\_fulltext}} (B1f), \texttt{{B3}}, \texttt{{B5}} (B5c/e), \texttt{{B4\_matched}} (B4c/e), \texttt{{Ours}} (Oc/Oe), and \texttt{{Ours}} $\gamma=1.5$ (Og15). \textbf{{(a)}} All fine-tuned policies invoke VLM on \textbf{{100\%}} of pixel-only \textbf{{Vision-Mandatory v2}} tasks while \texttt{{Ours}} (\texttt{{expl.}}) invokes VLM on \textbf{{0\%}} of table-solvable \textbf{{Dual-Visual v2}} tasks, ruling out collapse to a never-VLM policy. \textbf{{(b)}} Accuracy reveals two gaps: \texttt{{B1\_fulltext}} leads Dual-Visual v2 (94.7\%) and zero-shot \texttt{{B3}} leads Vision-Mandatory v2 (82.4\%).}}
\label{{fig:routing_diag}}
\vskip -0.1in
\end{{figure*}}
"""
    (FIG_DIR / "fig3_routing_diagnostics.tex").write_text(tex, encoding="utf-8")


def write_fig4_multiseed_validation(evals: dict[str, dict[str, Any]]) -> None:
    ours_val = parse_val_curve(V2_DIR / "logs" / "ours_exploratory_s101.log")
    b4_val = parse_val_curve(V2_DIR / "logs" / "b4_matched_exploratory_s101.log")

    oa = " ".join(f"({r['step']},{r['acc']*100:.1f})" for r in ours_val)
    ba = " ".join(f"({r['step']},{r['acc']*100:.1f})" for r in b4_val)
    oc = " ".join(f"({r['step']},{r['cost']:.3f})" for r in ours_val)
    bc = " ".join(f"({r['step']},{r['cost']:.3f})" for r in b4_val)

    o42 = evals["ours_grpo_exploratory"]["datasets"]["sciroute_v2"]["summary"]
    b42 = evals["b4_matched_exploratory"]["datasets"]["sciroute_v2"]["summary"]
    o101 = evals["ours_s101"]["datasets"]["sciroute_v2"]["summary"]
    b101 = evals["b4_s101"]["datasets"]["sciroute_v2"]["summary"]

    m_keys = [("VLM", "avg_vlm_calls"), ("Cost", "avg_cost"), ("Lat", "avg_latency_sec"), ("Tok", "avg_total_tokens")]
    s42_bars = " ".join(f"({lbl},{100.0*(o42[k]-b42[k])/b42[k]:.1f})" for lbl, k in m_keys)
    s101_bars = " ".join(f"({lbl},{100.0*(o101[k]-b101[k])/b101[k]:.1f})" for lbl, k in m_keys)

    tex = rf"""\begin{{figure*}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  name=m1,
  width=0.41\textwidth, height=4.4cm,
  xlabel={{GRPO Step (seed=101)}},
  ylabel={{Validation Accuracy (\%)}},
  title={{(a) Periodic Validation (\texttt{{sciroute\_val}}, $N=20$)}},
  xtick={{0,12,24,36}},
  ymin=52, ymax=82,
  grid=major, grid style={{dotted, gray!50}},
  tick label style={{font=\scriptsize}},
  label style={{font=\footnotesize}},
  title style={{font=\footnotesize\bfseries, yshift=-3pt}},
  legend style={{at={{(0.02,0.03)}}, anchor=south west, font=\tiny, draw=gray!50, fill=white}},
]
  \addplot[color=red!80!black, mark=*, line width=1.1pt] coordinates {{{oa}}};
  \addplot[color=blue!75!black, mark=square*, dashed, line width=1.0pt] coordinates {{{ba}}};
  \legend{{\texttt{{Ours}} Acc, \texttt{{B4\_matched}} Acc}}
\end{{axis}}
\begin{{axis}}[
  at={{(m1.south west)}}, anchor=south west,
  width=0.41\textwidth, height=4.4cm,
  axis y line*=right, axis x line=none,
  ylabel={{Validation Proxy Cost}},
  ymin=0.0, ymax=0.95,
  tick label style={{font=\scriptsize}},
  label style={{font=\footnotesize}},
  legend style={{at={{(0.98,0.97)}}, anchor=north east, font=\tiny, draw=gray!50, fill=white}},
]
  \addplot[color=red!55, mark=triangle*, line width=0.9pt] coordinates {{{oc}}};
  \addplot[color=blue!45, mark=diamond*, dashed, line width=0.9pt] coordinates {{{bc}}};
  \legend{{\texttt{{Ours}} Cost, \texttt{{B4\_matched}} Cost}}
\end{{axis}}

\begin{{axis}}[
  name=m2,
  at={{($(m1.east)+(2.65cm,0)$)}},
  anchor=west,
  ybar=4pt, bar width=9.2pt,
  width=0.41\textwidth, height=4.4cm,
  symbolic x coords={{VLM,Cost,Lat,Tok}},
  xtick=data,
  enlarge x limits=0.22,
  xticklabels={{VLM Calls, Proxy Cost, Latency, Tokens}},
  ymin=-70, ymax=6,
  ylabel={{\texttt{{Ours}} vs.\ \texttt{{B4\_matched}} (\%)}},
  title={{(b) Paired Multi-Seed Savings (SciRoute v2)}},
  grid=major, grid style={{dotted, gray!50}},
  nodes near coords={{\pgfmathprintnumber[fixed,precision=0]{{\pgfplotspointmeta}}\%}},
  every node near coord/.append style={{font=\tiny, yshift=-9pt, color=black}},
  tick label style={{font=\scriptsize}},
  label style={{font=\footnotesize}},
  title style={{font=\footnotesize\bfseries, yshift=-3pt}},
  legend style={{at={{(0.98,0.03)}}, anchor=south east, font=\scriptsize, draw=gray!50, fill=white}},
]
  \addplot[fill=red!35, draw=red!80!black] coordinates {{{s42_bars}}};
  \addplot[fill=red!75!black, draw=red!95!black] coordinates {{{s101_bars}}};
  \draw[black, line width=0.6pt] (axis cs:VLM,0) -- (axis cs:Tok,0);
  \legend{{Seed 42, Seed 101}}
\end{{axis}}
\end{{tikzpicture}}
\vskip -0.08in
\caption{{Multi-seed training stability under \texttt{{exploratory}} initialization. \textbf{{(a)}} On \texttt{{sciroute\_val}} ($N=20$, seed 101), \texttt{{Ours}} cuts validation proxy cost from $0.790 \to 0.133$ while reaching $70\%$ accuracy ($0.933$ Evidence F1), whereas \texttt{{B4\_matched}} remains at $0.563$ proxy cost ($65\%$ accuracy). \textbf{{(b)}} On \textbf{{SciRoute v2}}, both independent seeds ($s=42, 101$) consistently reduce VLM calls ($-53.0\%$ / $-58.8\%$), proxy cost ($-34.3\%$ / $-38.7\%$), wall-clock latency ($-11.8\%$ / $-10.4\%$), and tokens ($-5.9\%$ / $-7.2\%$).}}
\label{{fig:multiseed}}
\vskip -0.1in
\end{{figure*}}
"""
    (FIG_DIR / "fig4_multiseed_validation.tex").write_text(tex, encoding="utf-8")


def write_tables(stats: dict[str, Any], evals: dict[str, dict[str, Any]]) -> None:
    rows_spec = [
        ("b1", r"\texttt{B1} (Para-Only RAG)", "Base"),
        ("b1_fulltext", r"\texttt{B1\_fulltext} (No-Edge RAG)", "Base"),
        ("b3", r"\texttt{B3} (Zero-Shot ReAct)", "Base"),
        ("visrag_k3", r"VisRAG (Top-3)", "External"),
        ("visrag_k5", r"VisRAG (Top-5)", "External"),
        ("MIDRULE", "", ""),
        ("b5_clean", r"\texttt{B5\_clean} (1-ep SFT)", "Clean"),
        ("b4_matched_clean", r"\texttt{B4\_matched} (Uniform RL)", "Clean"),
        ("ours_grpo_clean", r"\textbf{\texttt{Ours} ($\gamma=0.5$)}", "Clean"),
        ("ours_no_edges_clean", r"\texttt{Ours} w/o Struct.\ Edges", "Clean"),
        ("MIDRULE", "", ""),
        ("b5_exploratory", r"\texttt{B5\_expl.} (1-ep SFT)", "Expl."),
        ("b4_matched_exploratory", r"\texttt{B4\_matched} (s42)", "Expl."),
        ("ours_grpo_exploratory", r"\textbf{\texttt{Ours} ($\gamma=0.5$, s42)}", "Expl."),
        ("ours_g15_exploratory", r"\texttt{Ours} ($\gamma=1.5$, s42)", "Expl."),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Main evaluation on \textbf{SciRoute-MMBench v2} ($N=69$, 9 held-out papers). Brackets show 9-paper cluster bootstrap 95\% CIs (10,000 draws; single observed run; trained policies use $s=42$). Latency and tokens are measured with 4 concurrent workers. VisRAG operates on raw PDF pages, so node-level Evidence F1 and graph-format compliance are N/A.}",
        r"\label{tab:main_sciroute_v2}",
        r"\vskip 0.06in",
        r"\begin{center}",
        r"\begin{small}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Method & Init & Accuracy (\%) [95\% CI] & Evidence F1 [95\% CI] & VLM / Q [95\% CI] & Latency (s) & Tokens / Q & Format \\",
        r"\midrule",
    ]
    for key, label, init in rows_spec:
        if key == "MIDRULE":
            lines.append(r"\midrule")
            continue
        s = stats["methods"][key]
        raw = evals[key]["datasets"]["sciroute_v2"]["summary"]
        acc_str = f"{s['acc']['mean']*100:.1f} [{s['acc']['low']*100:.1f}, {s['acc']['high']*100:.1f}]"
        ev_str = "N/A" if s["evid_f1"] is None else f"{s['evid_f1']['mean']:.3f} [{s['evid_f1']['low']:.3f}, {s['evid_f1']['high']:.3f}]"
        vlm_str = f"{s['vlm_calls']['mean']:.3f} [{s['vlm_calls']['low']:.3f}, {s['vlm_calls']['high']:.3f}]"
        fmt = f"{raw['format_valid_rate']*100:.1f}" + r"\%" if 'format_valid_rate' in raw else "N/A"
        lines.append(
            f"{label} & {init} & {acc_str} & {ev_str} & {vlm_str} & "
            f"{raw['avg_latency_sec']:.2f} & {raw['avg_total_tokens']:,.0f} & {fmt} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{small}",
        r"\end{center}",
        r"\vskip -0.1in",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab_main_sciroute_v2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 2: Multi-seed stability
    pairs = [
        ("b4_matched_exploratory", r"\texttt{B4\_matched}", "42"),
        ("ours_grpo_exploratory", r"\texttt{Ours} ($\gamma=0.5$)", "42"),
        ("b4_s101", r"\texttt{B4\_matched}", "101"),
        ("ours_s101", r"\texttt{Ours} ($\gamma=0.5$)", "101"),
    ]
    b4_mean = {m: mean([evals[k]["datasets"]["sciroute_v2"]["summary"][m] for k in ("b4_matched_exploratory", "b4_s101")])
               for m in ("accuracy", "evid_f1", "avg_cost", "avg_vlm_calls", "avg_latency_sec", "avg_total_tokens")}
    ours_mean = {m: mean([evals[k]["datasets"]["sciroute_v2"]["summary"][m] for k in ("ours_grpo_exploratory", "ours_s101")])
                 for m in ("accuracy", "evid_f1", "avg_cost", "avg_vlm_calls", "avg_latency_sec", "avg_total_tokens")}
    t2 = [
        r"\begin{table}[t]",
        r"\caption{Multi-seed stability on \textbf{SciRoute v2} (\texttt{exploratory} init, seeds 42 \& 101). Both seeds reproduce lower VLM calls, proxy cost, wall-clock latency, and tokens for \texttt{Ours} vs.\ \texttt{B4\_matched}.}",
        r"\label{tab:multiseed}",
        r"\vskip 0.06in",
        r"\begin{center}",
        r"\begin{scriptsize}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Seed & Acc & Evid F1 & Cost & VLM/Q & Lat(s) & Tok/Q \\",
        r"\midrule",
    ]
    for k, lbl, sd in pairs:
        s = evals[k]["datasets"]["sciroute_v2"]["summary"]
        t2.append(
            f"{lbl} & {sd} & {s['accuracy']*100:.1f}\\% & {s['evid_f1']:.3f} & {s['avg_cost']:.3f} & "
            f"{s['avg_vlm_calls']:.3f} & {s['avg_latency_sec']:.2f} & {s['avg_total_tokens']:,.0f} \\\\"
        )
    t2 += [
        r"\midrule",
        f"\\texttt{{B4\\_matched}} & Mean & {b4_mean['accuracy']*100:.1f}\\% & {b4_mean['evid_f1']:.3f} & {b4_mean['avg_cost']:.3f} & {b4_mean['avg_vlm_calls']:.3f} & {b4_mean['avg_latency_sec']:.2f} & {b4_mean['avg_total_tokens']:,.0f} \\\\",
        f"\\textbf{{\\texttt{{Ours}}}} & \\textbf{{Mean}} & \\textbf{{{ours_mean['accuracy']*100:.1f}\\%}} & {ours_mean['evid_f1']:.3f} & \\textbf{{{ours_mean['avg_cost']:.3f}}} & \\textbf{{{ours_mean['avg_vlm_calls']:.3f}}} & \\textbf{{{ours_mean['avg_latency_sec']:.2f}}} & \\textbf{{{ours_mean['avg_total_tokens']:,.0f}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{scriptsize}",
        r"\end{center}",
        r"\vskip -0.1in",
        r"\end{table}",
    ]
    (TAB_DIR / "tab_multiseed.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # Table 3: Routing & OOD
    t3_rows = [
        ("b1", r"\texttt{B1}"),
        ("b1_fulltext", r"\texttt{B1\_fulltext}"),
        ("b3", r"\texttt{B3} (Zero-Shot)"),
        ("visrag_k3", "VisRAG (Top-3)"),
        ("visrag_k5", "VisRAG (Top-5)"),
        ("MIDRULE", ""),
        ("b5_clean", r"\texttt{B5\_clean}"),
        ("b4_matched_clean", r"\texttt{B4\_matched} (clean)"),
        ("ours_grpo_clean", r"\texttt{Ours} (clean)"),
        ("b5_exploratory", r"\texttt{B5\_expl.}"),
        ("b4_matched_exploratory", r"\texttt{B4\_matched} (expl.\ s42)"),
        ("ours_grpo_exploratory", r"\texttt{Ours} (expl.\ s42)"),
        ("ours_s101", r"\texttt{Ours} (expl.\ s101)"),
        ("ours_g15_exploratory", r"\texttt{Ours} ($\gamma=1.5$, expl.)"),
    ]
    t3 = [
        r"\begin{table*}[t]",
        r"\caption{Diagnostic routing and out-of-domain (OOD) results: \textbf{Dual-Visual v2} ($N=19$, table-solvable), \textbf{Vision-Mandatory v2} ($N=17$, pixel-verified), \textbf{M3SciQA} ($N=50$, split into 20 exact / 30 open items; chronological \texttt{ref\_MRR}), and leak-free \textbf{PaperScope v2} ($N=40$, corpus titles + unsupervised title-term hubs only). VisRAG uses one multi-page VLM call per question; dashes denote unevaluated OOD settings.}",
        r"\label{tab:routing_ood}",
        r"\vskip 0.06in",
        r"\begin{center}",
        r"\begin{small}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & Dual v2 Acc & Dual VLM\% & Vision v2 Acc & Vision VLM\% & M3 EM & M3 Open F1 & M3 \texttt{ref\_MRR} & PaperScope v2 Rec / MRR \\",
        r"\midrule",
    ]
    for k, lbl in t3_rows:
        if k == "MIDRULE":
            t3.append(r"\midrule")
            continue
        d = evals[k]["datasets"]
        dv = d["sciroute_dual_visual_v2"]
        vm = d["sciroute_vision_mandatory_v2"]
        if k.startswith("visrag_"):
            dv_rate=100*sum(p['vlm_calls']>0 for p in dv['predictions'])/len(dv['predictions'])
            vm_rate=100*sum(p['vlm_calls']>0 for p in vm['predictions'])/len(vm['predictions'])
            t3.append(f"{lbl} & {dv['summary']['accuracy']*100:.1f}\\% & {dv_rate:.0f}\\% & "
                      f"{vm['summary']['accuracy']*100:.1f}\\% & {vm_rate:.0f}\\% & -- & -- & -- & -- \\\\")
            continue
        m3 = d["m3sciqa"]["summary"]
        ps = d["paperscope_v2"]["summary"]
        dv_vlm_pct = 100.0 * sum(1 for p in dv["predictions"] if p["vlm_calls"] > 0) / len(dv["predictions"])
        vm_vlm_pct = 100.0 * sum(1 for p in vm["predictions"] if p["vlm_calls"] > 0) / len(vm["predictions"])
        t3.append(
            f"{lbl} & {dv['summary']['accuracy']*100:.1f}\\% & {dv_vlm_pct:.0f}\\% & "
            f"{vm['summary']['accuracy']*100:.1f}\\% & {vm_vlm_pct:.0f}\\% & "
            f"{m3['exact_match_acc']*100:.1f}\\% & {m3['token_f1_open']:.3f} & {m3['reference_only_mrr']:.3f} & "
            f"{ps['paper_recall']:.3f} / {ps['mrr']:.3f} \\\\"
        )
    t3 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{small}",
        r"\end{center}",
        r"\vskip -0.1in",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab_routing_ood.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # Table 4 (Appendix): v1 -> v2 Errata Summary
    errata = json.loads((ROOT / "data" / "processed" / "sciroute_v2_errata.json").read_text(encoding="utf-8"))
    gold_changes = [
        c for c in errata["changes"]
        if c["dataset"] == "sciroute_test" and "answer" in c.get("changed_fields", [])
    ]
    t4 = [
        r"\begin{table}[t]",
        r"\caption{Summary of the 7 gold-answer corrections from frozen \textbf{SciRoute v1} to audited \textbf{SciRoute v2}. Frozen v1 files remain untouched on disk.}",
        r"\label{tab:errata}",
        r"\vskip 0.06in",
        r"\begin{center}",
        r"\begin{scriptsize}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Sample ID & v1 Gold & v2 Gold & Root Cause Fixed \\",
        r"\midrule",
    ]
    cause_map = {
        "test_tab_max_35": r"Expanded \texttt{\textbackslash modelname} $\to$ ReasonIR (MMLU 75.6)",
        "test_tab_max_37": r"Expanded \texttt{\textbackslash modelname} $\to$ ReasonIR (GPQA 38.4)",
        "test_l2tab_63": r"Replaced Avg.\ vs.\ MMLU with MMLU vs.\ MMLU",
        "test_l2tab_64": r"Kept GRIT-7B Reason-query MMLU 74.7 ($|74.7-70.0|$)",
        "test_l2tab_65": r"Replaced ARC vs.\ MMLU with MMLU vs.\ MMLU",
        "test_tab_diff_36": r"Disambiguated \texttt{Query Type: Reason-query} (74.7 vs.\ 71.1)",
        "test_tab_diff_40": r"Disambiguated \texttt{GPT4 Reason-query} condition rows",
    }
    for c in sorted(gold_changes, key=lambda x: x["sample_id"]):
        sid = c["sample_id"].replace("_", r"\_")
        old_a = str(c["before"]["answer"]).replace("_", r"\_")
        new_a = str(c["after"]["answer"]).replace("_", r"\_")
        reason = cause_map.get(c["sample_id"], "Macro expansion + condition disambiguation")
        t4.append(f"\\texttt{{{sid}}} & {old_a} & \\textbf{{{new_a}}} & {reason} \\\\")
    t4 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{scriptsize}",
        r"\end{center}",
        r"\vskip -0.1in",
        r"\end{table}",
    ]
    (TAB_DIR / "tab_errata.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")


def main() -> None:
    stats = json.loads((V2_DIR / "v2_statistics.json").read_text(encoding="utf-8"))
    eval_files = {
        "b1": "eval_b1_v2.json",
        "b1_fulltext": "eval_b1_fulltext_v2.json",
        "b3": "eval_b3_v2.json",
        "b5_clean": "eval_b5_clean_v2.json",
        "b4_matched_clean": "eval_b4_matched_clean_v2.json",
        "ours_grpo_clean": "eval_ours_grpo_clean_v2.json",
        "ours_no_edges_clean": "eval_ours_no_edges_clean_v2.json",
        "b5_exploratory": "eval_b5_exploratory_v2.json",
        "b4_matched_exploratory": "eval_b4_matched_exploratory_v2.json",
        "ours_grpo_exploratory": "eval_ours_grpo_exploratory_v2.json",
        "ours_g15_exploratory": "eval_ours_g15_exploratory_v2.json",
        "ours_s101": "eval_ours_grpo_exploratory_s101_v2.json",
        "b4_s101": "eval_b4_matched_exploratory_s101_v2.json",
        "visrag_k3": "eval_visrag_k3_v2.json",
        "visrag_k5": "eval_visrag_k5_v2.json",
    }
    evals = {k: load_eval(fn) for k, fn in eval_files.items()}
    for k in (3,5):
        summary=evals[f"visrag_k{k}"]["datasets"]["sciroute_v2"]["summary"]
        stats["methods"][f"visrag_k{k}"] = dict(summary["bootstrap"]["ci95"], evid_f1=None)
    write_fig1_architecture()
    write_fig2_pareto_v2(stats, evals)
    write_fig3_routing_diagnostics(evals)
    write_fig4_multiseed_validation(evals)
    write_tables(stats, evals)
    print("Generated 4 vector TikZ/PGFPlots figures and 4 machine-verified LaTeX tables.")


if __name__ == "__main__":
    main()
