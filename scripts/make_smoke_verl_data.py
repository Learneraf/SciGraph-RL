"""Generate smoke SciHeteroGraph JSON + veRL-formatted train/val parquet files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from scigraph_rl.baselines.b3_react_agent import SYSTEM_PROMPT
from scigraph_rl.graph.latex_builder import LatexGraphBuilder
from scigraph_rl.graph.schema import PaperMeta


def _draw_chart(path: Path, title: str, curve_pts: list[tuple[int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (480, 280), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 30, 440, 240], outline=(30, 41, 59), width=2)
    draw.line(curve_pts, fill=(220, 38, 38), width=4)
    draw.text((55, 42), title, fill=(15, 23, 42))
    draw.text((190, 248), "Normalized Cost (0.0 -> 1.0)", fill=(71, 85, 105))
    draw.text((55, 85), "MatrixFactor: 90% GPT-4 @ 35% Cost", fill=(220, 38, 38))
    img.save(path)


def build_smoke_assets(repo_root: Path) -> None:
    raw_dir = repo_root / "data" / "processed" / "smoke_papers"
    fig_dir = repo_root / "data" / "processed" / "smoke_figs"
    p1 = raw_dir / "2406.18665"
    p2 = raw_dir / "2403.12031"
    p1.mkdir(parents=True, exist_ok=True)
    p2.mkdir(parents=True, exist_ok=True)

    _draw_chart(
        fig_dir / "pareto.png",
        "RouteLLM Cost-Quality Pareto (RouterBench)",
        [(60, 215), (140, 145), (210, 90), (320, 65), (420, 55)],
    )
    _draw_chart(
        fig_dir / "routerbench_curve.png",
        "RouterBench PGR vs Normalized Cost",
        [(60, 220), (150, 150), (240, 110), (340, 92), (420, 88)],
    )

    (p1 / "refs.bib").write_text(
        """
@article{hu2024routerbench,
  title={RouterBench: A Benchmark for Multi-LLM Routing System},
  author={Qitian Jason Hu and Jacob Bieker},
  journal={arXiv:2403.12031},
  year={2024}
}
""",
        encoding="utf-8",
    )
    (p1 / "main.tex").write_text(
        rf"""
\documentclass{{article}}
\title{{RouteLLM: Learning to Route LLMs with Preference Data}}
\begin{{document}}
\begin{{abstract}}
Preference-based LLM routers learn cost-quality tradeoffs across strong and weak models.
\end{{abstract}}
\section{{Experiments}}
We evaluate on RouterBench~\cite{{hu2024routerbench}} in Table~\ref{{tab:main}}.
Figure~\ref{{fig:pareto}} shows MatrixFactor achieving 90\% of GPT-4 quality at 35\% strong-model calls.
\begin{{table}}[t]
\caption{{Routing accuracy on RouterBench and MT-Bench.}}
\label{{tab:main}}
\begin{{tabular}}{{lcc}}
\toprule
Method & RouterBench & MTBench \\
\midrule
Random & 62.4 & 71.0 \\
MatrixFactor & \textbf{{84.2}} & 88.5 \\
\bottomrule
\end{{tabular}}
\end{{table}}
\begin{{figure}}[t]
\includegraphics{{{fig_dir / 'pareto.png'}}}
\caption{{Cost-quality Pareto curve on RouterBench.}}
\label{{fig:pareto}}
\end{{figure}}
\begin{{equation}}
\label{{eq:winprob}}
P(y_w \succ y_l \mid x) = \sigma(s(x, M_w) - s(x, M_l))
\end{{equation}}
\end{{document}}
""",
        encoding="utf-8",
    )

    (p2 / "main.tex").write_text(
        rf"""
\documentclass{{article}}
\title{{RouterBench: A Benchmark for Multi-LLM Routing System}}
\begin{{document}}
\begin{{abstract}}
RouterBench benchmarks multi-LLM routing cost vs accuracy across reasoning tasks.
\end{{abstract}}
\section{{Benchmark Results}}
Table~\ref{{tab:rb_main}} compares routers on RouterBench, and Figure~\ref{{fig:rb_curve}} plots PGR.
\begin{{table}}[t]
\caption{{RouterBench summary metrics across baselines.}}
\label{{tab:rb_main}}
\begin{{tabular}}{{lcc}}
\toprule
Router & AvgScore & AvgCost \\
\midrule
Oracle & 89.1 & 0.42 \\
kNNRouter & 79.4 & 0.28 \\
\bottomrule
\end{{tabular}}
\end{{table}}
\begin{{figure}}[t]
\includegraphics{{{fig_dir / 'routerbench_curve.png'}}}
\caption{{PGR vs normalized cost on RouterBench.}}
\label{{fig:rb_curve}}
\end{{figure}}
\end{{document}}
""",
        encoding="utf-8",
    )

    builder = LatexGraphBuilder(min_chars=40, max_chars=800)
    graph = builder.build_corpus(
        [
            (
                "2406.18665",
                p1,
                PaperMeta(
                    paper_id="2406.18665",
                    title="RouteLLM: Learning to Route LLMs with Preference Data",
                    authors=["Isaac Ong", "Amjad Almahairi"],
                    year=2024,
                    arxiv_id="2406.18665",
                ),
            ),
            (
                "2403.12031",
                p2,
                PaperMeta(
                    paper_id="2403.12031",
                    title="RouterBench: A Benchmark for Multi-LLM Routing System",
                    authors=["Qitian Jason Hu", "Jacob Bieker"],
                    year=2024,
                    arxiv_id="2403.12031",
                ),
            ),
        ]
    )
    graph_out = repo_root / "data" / "processed" / "smoke_scigraph.json"
    graph.save_json(graph_out)

    # Also rewrite smoke_scigraph.json image paths to /workspace/... for inside container
    text = graph_out.read_text(encoding="utf-8").replace(str(repo_root), "/workspace")
    graph_out.write_text(text, encoding="utf-8")

    queries = [
        {
            "query": "In RouteLLM Table 1 (RouterBench), how much higher accuracy does MatrixFactor achieve than Random?",
            "answer": "21.8",
            "gold_nodes": ["2406.18665::tab:main"],
            "answer_type": "numeric",
        },
        {
            "query": "In RouterBench Table 1, what is the AvgScore difference between Oracle and kNNRouter?",
            "answer": "9.7",
            "gold_nodes": ["2403.12031::tab:rb_main"],
            "answer_type": "numeric",
        },
        {
            "query": "Compare MatrixFactor RouterBench score (RouteLLM) vs kNNRouter AvgScore (RouterBench); what is the difference?",
            "answer": "4.8",
            "gold_nodes": ["2406.18665::tab:main", "2403.12031::tab:rb_main"],
            "answer_type": "numeric",
        },
        {
            "query": "According to the RouteLLM Pareto figure, what percentage of GPT-4 quality is achieved at 35% cost?",
            "answer": "90",
            "gold_nodes": ["2406.18665::fig:pareto"],
            "answer_type": "numeric",
        },
    ]

    def _to_rows(items: list[dict], repeat: int) -> list[dict]:
        rows: list[dict] = []
        for rep in range(repeat):
            for idx, item in enumerate(items):
                rows.append(
                    {
                        "data_source": "scigraph_smoke",
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": item["query"]},
                        ],
                        "agent_name": "tool_agent",
                        "ability": "scientific_multimodal_graph_rag",
                        "reward_model": {
                            "style": "rule",
                            "ground_truth": {
                                "answer": item["answer"],
                                "gold_nodes": item["gold_nodes"],
                                "answer_type": item["answer_type"],
                            },
                        },
                        "extra_info": {
                            "sample_id": f"smoke_{rep}_{idx}",
                            "query": item["query"],
                            "reward_config_path": "/workspace/configs/reward_ours.yaml",
                        },
                    }
                )
        return rows

    train_path = repo_root / "data" / "processed" / "smoke_train.parquet"
    val_path = repo_root / "data" / "processed" / "smoke_val.parquet"
    pd.DataFrame(_to_rows(queries, repeat=2)).to_parquet(train_path, index=False)
    pd.DataFrame(_to_rows(queries, repeat=1)).to_parquet(val_path, index=False)
    print(f"Saved graph: {graph_out}")
    print(f"Saved smoke_train ({len(queries)*2} rows): {train_path}")
    print(f"Saved smoke_val ({len(queries)} rows): {val_path}")


if __name__ == "__main__":
    build_smoke_assets(Path(__file__).resolve().parents[1])
