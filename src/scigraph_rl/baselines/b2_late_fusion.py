"""B2: Static Multimodal Late-Fusion RAG baseline (TrioRAG / ColQwen2 style, single-pass RRF)."""

from __future__ import annotations

from scigraph_rl.env.graph_env import StepRecord, TrajectoryRecord
from scigraph_rl.env.vlm_client import BaseVLMClient, MockVLMClient
from scigraph_rl.graph.retriever import HybridNodeRetriever
from scigraph_rl.graph.schema import NodeType
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.reward.reward_fn import parse_final_response

from .llm_client import ChatCallable


class StaticMultimodalLateFusionBaseline:
    """Single-step RRF late fusion over text, table, and top-k figure VLM summaries (no graph hops)."""

    def __init__(
        self,
        graph: SciHeteroGraph,
        chat_fn: ChatCallable,
        vlm_client: BaseVLMClient | None = None,
        retriever: HybridNodeRetriever | None = None,
        top_k_text: int = 6,
        top_k_figures: int = 3,
        rrf_k: int = 60,
    ) -> None:
        self.graph = graph
        self.chat_fn = chat_fn
        self.vlm_client = vlm_client or MockVLMClient()
        self.retriever = retriever or HybridNodeRetriever(graph)
        self.top_k_text = top_k_text
        self.top_k_figures = top_k_figures
        self.rrf_k = rrf_k

    def run(self, query: str) -> TrajectoryRecord:
        traj = TrajectoryRecord(query=query)
        text_hits = self.retriever.search(
            query=query,
            top_k=self.top_k_text,
            node_types=[NodeType.PARAGRAPH, NodeType.TABLE, NodeType.EQUATION],
        )
        fig_hits = self.retriever.search(
            query=query,
            top_k=self.top_k_figures,
            node_types=[NodeType.FIGURE],
        )

        # Late-fusion ranking via RRF across text/table stream and visual figure stream
        fused_scores: dict[str, float] = {}
        for stream in (text_hits, fig_hits):
            for rank, h in enumerate(stream, start=1):
                nid = h["node_id"]
                fused_scores[nid] = fused_scores.get(nid, 0.0) + 1.0 / (self.rrf_k + rank)

        traj.record_step(
            StepRecord(
                step_idx=1,
                tool_name="search_nodes",
                arguments={"query": query, "streams": ["text_table_eq", "figure"]},
                observation=f"Fused {len(text_hits)} text/table hits and {len(fig_hits)} figure hits.",
                ok=True,
                cost=0.10,
                accessed_nodes=[h["node_id"] for h in text_hits + fig_hits],
            )
        )

        context_blocks: list[str] = []
        for h in text_hits:
            node = self.graph.get_node(h["node_id"])
            body = node.text[:900] if node else h["snippet"]
            context_blocks.append(f"[{h['node_id']} | {h['node_type']}]\n{body}")

        # Fixed static VLM inspection on top-k retrieved figures regardless of query modality
        for idx, fh in enumerate(fig_hits, start=2):
            fnode = self.graph.get_node(fh["node_id"])
            if fnode is None:
                continue
            caption = str(fnode.metadata.get("caption", fnode.text))
            image_paths = list(fnode.metadata.get("image_paths", []))
            vlm_obs = self.vlm_client.inspect_figure(image_paths=image_paths, caption=caption, query=query)
            traj.record_step(
                StepRecord(
                    step_idx=idx,
                    tool_name="inspect_figure_vlm",
                    arguments={"figure_node_id": fnode.node_id, "question": query},
                    observation=vlm_obs,
                    ok=True,
                    cost=1.00,
                    accessed_nodes=[fnode.node_id],
                )
            )
            context_blocks.append(f"[{fnode.node_id} | FIGURE]\nCaption: {caption}\nVLM Summary: {vlm_obs}")

        prompt = (
            "Synthesize an answer using the fused multimodal evidence below.\n"
            "Return `<answer>...</answer>` and `<citations>[...]</citations>`.\n\n"
            f"Question: {query}\n\nEvidence:\n" + "\n\n".join(context_blocks)
        )
        msg = self.chat_fn([{"role": "user", "content": prompt}], None)
        ans, cits, fmt_ok = parse_final_response(str(msg.get("content") or ""))
        traj.final_answer = ans
        traj.cited_nodes = cits
        traj.format_valid = fmt_ok
        return traj
