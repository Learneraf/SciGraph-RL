"""B1: Flat Text-Only RAG baseline (BM25 + Dense over PARAGRAPH & PAPER nodes)."""

from __future__ import annotations

from scigraph_rl.env.graph_env import StepRecord, TrajectoryRecord
from scigraph_rl.graph.retriever import HybridNodeRetriever, _node_search_text
from scigraph_rl.graph.schema import NodeType
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.reward.reward_fn import parse_final_response

from .llm_client import ChatCallable


class FlatTextRAGBaseline:
    """Retrieves top-k PARAGRAPH/PAPER text nodes in a single pass and asks an LLM to answer."""

    def __init__(
        self,
        graph: SciHeteroGraph,
        chat_fn: ChatCallable,
        retriever: HybridNodeRetriever | None = None,
        top_k: int = 6,
        fulltext: bool = False,
    ) -> None:
        self.graph = graph
        self.chat_fn = chat_fn
        self.top_k = top_k
        self.fulltext = fulltext
        self.node_types = ([NodeType.PAPER, NodeType.SECTION, NodeType.PARAGRAPH,
                            NodeType.TABLE, NodeType.EQUATION, NodeType.FIGURE]
                           if fulltext else [NodeType.PARAGRAPH, NodeType.PAPER])
        if fulltext and (retriever is None or NodeType.SECTION not in retriever.index_node_types):
            self.retriever = HybridNodeRetriever(
                graph, embed_fn=retriever.embed_fn if retriever else None,
                rrf_k=retriever.rrf_k if retriever else 60, index_node_types=self.node_types)
        else:
            self.retriever = retriever or HybridNodeRetriever(graph)

    def run(self, query: str) -> TrajectoryRecord:
        hits = self.retriever.search(
            query=query,
            top_k=self.top_k,
            node_types=self.node_types,
        )
        traj = TrajectoryRecord(query=query)
        accessed = [h["node_id"] for h in hits]
        context = "\n".join(
            f"[{h['node_id']}] " + (_node_search_text(self.graph.get_node(h['node_id']))
                                     if self.fulltext else h['snippet']) for h in hits)
        traj.record_step(
            StepRecord(
                step_idx=1,
                tool_name="search_nodes",
                arguments={"query": query, "top_k": self.top_k, "node_types": [nt.value for nt in self.node_types]},
                observation=context,
                ok=True,
                cost=0.05,
                accessed_nodes=accessed,
            )
        )

        prompt = (
            "Answer the scientific question strictly using the text passages below.\n"
            "Return `<answer>...</answer>` and `<citations>[...]</citations>` containing node IDs.\n\n"
            f"Question: {query}\n\nContext:\n{context}"
        )
        msg = self.chat_fn([{"role": "user", "content": prompt}], None)
        raw_content = str(msg.get("content") or "")
        ans, cits, fmt_ok = parse_final_response(raw_content)
        traj.final_answer = ans
        traj.cited_nodes = cits
        traj.format_valid = fmt_ok
        return traj


class FullTextRAGBaseline(FlatTextRAGBaseline):
    """B1_fulltext: one flat search across every text-bearing scientific node type."""

    def __init__(self, graph, chat_fn, retriever=None, top_k=6):
        super().__init__(graph, chat_fn, retriever, top_k, fulltext=True)
