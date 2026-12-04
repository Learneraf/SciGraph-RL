"""CLI to build a SciHeteroGraph JSON index from a directory of arXiv LaTeX folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from scigraph_rl.graph.latex_builder import LatexGraphBuilder
from scigraph_rl.graph.schema import PaperMeta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SciHeteroGraph from arXiv LaTeX paper directories.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Root folder containing <paper_id>/ subdirectories.")
    parser.add_argument("--config", type=Path, default=Path("configs/graph_config.yaml"), help="Graph config YAML.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path (overrides config).")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    chunk_cfg = cfg.get("chunking", {})
    cit_cfg = cfg.get("citation_linking", {})
    out_path = args.output or Path(cfg.get("output", {}).get("graph_json_path", "data/processed/scigraph.json"))

    builder = LatexGraphBuilder(
        min_chars=int(chunk_cfg.get("min_chars", 250)),
        max_chars=int(chunk_cfg.get("max_chars", 1400)),
        benchmark_hubs=cfg.get("benchmark_hubs"),
        title_similarity_threshold=float(cit_cfg.get("title_similarity_threshold", 0.90)),
    )

    paper_dirs = sorted(p for p in args.input_dir.iterdir() if p.is_dir())
    papers: list[tuple[str, Path, PaperMeta | None]] = []
    for pdir in paper_dirs:
        meta_path = pdir / "meta.json"
        meta = PaperMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8"))) if meta_path.exists() else None
        papers.append((pdir.name, pdir, meta))

    graph = builder.build_corpus(papers)
    saved = graph.save_json(out_path)
    print(f"Saved SciHeteroGraph to {saved}")
    print(json.dumps(graph.stats(), indent=2))


if __name__ == "__main__":
    main()
