"""Unit tests for SciHeteroGraph, LatexGraphBuilder, and HybridNodeRetriever."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scigraph_rl.graph.latex_builder import LatexGraphBuilder
from scigraph_rl.graph.retriever import HybridNodeRetriever
from scigraph_rl.graph.schema import EdgeType, NodeType, PaperMeta
from scigraph_rl.graph.store import SciHeteroGraph


class TestGraphBuilder(unittest.TestCase):
    def _build_two_paper_corpus(self, root: Path) -> SciHeteroGraph:
        p1 = root / "2406.18665"
        p2 = root / "2403.12031"
        (p1 / "figs").mkdir(parents=True)
        (p2 / "figs").mkdir(parents=True)
        (p1 / "figs" / "pareto.png").write_bytes(b"PNGDATA")
        (p2 / "figs" / "curve.png").write_bytes(b"PNGDATA")

        (p1 / "refs.bib").write_text(
            """
@article{hu2024rb,
  title={RouterBench: A Benchmark for Multi-LLM Routing},
  eprint={2403.12031},
  year={2024}
}
""",
            encoding="utf-8",
        )
        (p1 / "sec1.tex").write_text(
            r"""
% This comment must be stripped, keeping 50\% accuracy literal.
We achieve 50\% savings over GPT-4 in Table~\ref{tab:main} and compare with~\cite{hu2024rb}.
Figure~\ref{fig:sub_a} shows the Pareto frontier.
""",
            encoding="utf-8",
        )
        (p1 / "main.tex").write_text(
            r"""
\documentclass{article}
\title{RouteLLM: Preference-Based Routing}
\begin{document}
\begin{abstract}
Preference-based routing lowers inference cost.
\end{abstract}
\section{Results}
\input{sec1}
\begin{table}[t]
\caption{Performance on RouterBench.}
\label{tab:main}
\begin{tabular}{lcc}
\toprule
Method & \multicolumn{2}{c}{RouterBench} \\
\midrule
Random & 62.4 & 0.50 \\
MatrixFactor & \textbf{84.2} & 0.35 \\
\bottomrule
\end{tabular}
\end{table}
\begin{figure}[t]
\begin{subfigure}{0.5\linewidth}
\includegraphics{figs/pareto}
\label{fig:sub_a}
\end{subfigure}
\caption{Pareto plot on RouterBench.}
\label{fig:pareto}
\end{figure}
\begin{equation}
\label{eq:loss}
L = \log \sigma(s_w - s_l)
\end{equation}
\end{document}
""",
            encoding="utf-8",
        )

        (p2 / "main.tex").write_text(
            r"""
\documentclass{article}
\title{RouterBench: A Benchmark for Multi-LLM Routing}
\begin{document}
\section{Overview}
Results on RouterBench are listed in Table~\ref{tab:rb}.
\begin{table}[t]
\caption{RouterBench summary.}
\label{tab:rb}
\begin{tabular}{lc}
Model & Score \\
Oracle & 89.1 \\
\end{tabular}
\end{table}
\end{document}
""",
            encoding="utf-8",
        )

        builder = LatexGraphBuilder(min_chars=20, max_chars=800)
        return builder.build_corpus(
            [
                ("2406.18665", p1, PaperMeta(paper_id="2406.18665", title="RouteLLM: Preference-Based Routing", arxiv_id="2406.18665")),
                ("2403.12031", p2, PaperMeta(paper_id="2403.12031", title="RouterBench: A Benchmark for Multi-LLM Routing", arxiv_id="2403.12031")),
            ]
        )

    def test_latex_extraction_links_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = self._build_two_paper_corpus(root)

            # Table extraction & bold cells
            tab = graph.get_node("2406.18665::tab:main")
            self.assertIsNotNone(tab)
            self.assertEqual(tab.node_type, NodeType.TABLE)
            self.assertIn("MatrixFactor", tab.metadata["markdown"])
            self.assertTrue(len(tab.metadata["bold_cells"]) >= 1)

            # Subfigure label resolution -> parent figure node
            para = graph.get_node("2406.18665::p:1")
            self.assertIsNotNone(para)
            self.assertIn("50% savings", para.text)
            self.assertNotIn("must be stripped", para.text)

            refs = graph.get_refs("2406.18665::p:1", direction="outgoing")
            ref_targets = {n.node_id for _, n in refs["refers_to"]}
            self.assertIn("2406.18665::tab:main", ref_targets)
            self.assertIn("2406.18665::fig:pareto", ref_targets)

            # Reverse REFERENCED_BY from table back to paragraph
            rev_refs = graph.get_refs("2406.18665::tab:main", direction="incoming")
            self.assertEqual([n.node_id for _, n in rev_refs["referenced_by"]], ["2406.18665::p:1"])

            # Cross-paper CITES edge
            cit = graph.expand_citations("2406.18665::paper")
            self.assertEqual([n.node_id for _, n in cit["cites"]], ["2403.12031::paper"])

            # 2-hop BENCHMARK Hub linking across both papers
            hub_exp = graph.expand_benchmark_hub("2406.18665::tab:main")
            self.assertIn("bench::RouterBench", [h.node_id for h in hub_exp["hubs"]])
            peer_ids = {p.node_id for p in hub_exp["peer_nodes"]}
            self.assertIn("2403.12031::tab:rb", peer_ids)

            # JSON save/load round-trip
            json_path = root / "graph.json"
            graph.save_json(json_path)
            loaded = SciHeteroGraph.load_json(json_path)
            self.assertEqual(loaded.stats(), graph.stats())

    def test_hybrid_retriever_bm25_and_rrf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            graph = self._build_two_paper_corpus(Path(tmp))
            bm25_ret = HybridNodeRetriever(graph)
            hits = bm25_ret.search("MatrixFactor RouterBench", top_k=3, node_types=[NodeType.TABLE])
            self.assertEqual(hits[0]["node_id"], "2406.18665::tab:main")

            # Test RRF with deterministic mock dense embedding
            def _mock_embed(texts: list[str]) -> np.ndarray:
                vecs = []
                for t in texts:
                    low = t.lower()
                    vecs.append([float("pareto" in low), float("oracle" in low), float("matrixfactor" in low), 0.1])
                return np.asarray(vecs, dtype=np.float32)

            rrf_ret = HybridNodeRetriever(graph, embed_fn=_mock_embed)
            fig_hits = rrf_ret.search("pareto curve", top_k=2, node_types=[NodeType.FIGURE])
            self.assertEqual(fig_hits[0]["node_id"], "2406.18665::fig:pareto")


if __name__ == "__main__":
    unittest.main()
