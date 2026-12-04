"""Collect LLM Routing and Reasoning-Intensive Retrieval arXiv LaTeX sources & metadata."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from scigraph_rl.benchmarks.arxiv_downloader import (
    SEED_PAPER_QUERIES,
    download_arxiv_source,
    search_arxiv_api,
)


EXTRA_DOMAIN_QUERIES: list[tuple[str, int]] = [
    ("LLM routing cost quality", 15),
    ("multi-LLM router preference", 12),
    ("reasoning-intensive retrieval", 15),
    ("agentic retrieval reinforcement learning", 15),
    ("graph retrieval augmented generation reinforcement learning", 12),
]


def _make_bibtex(rec: dict[str, str], year: int) -> str:
    aid = rec["arxiv_id"].replace(".", "_")
    return (
        f"@article{{arxiv_{aid},\n"
        f"  title={{{rec['title']}}},\n"
        f"  author={{{rec['authors'] or 'Unknown'}}},\n"
        f"  journal={{arXiv preprint arXiv:{rec['arxiv_id']}}},\n"
        f"  year={{{year}}}\n"
        f"}}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect arXiv LaTeX sources for SciRoute corpus.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/arxiv_papers"))
    parser.add_argument("--max-papers", type=int, default=40)
    parser.add_argument("--search-delay", type=float, default=2.0)
    parser.add_argument("--download-delay", type=float, default=1.2)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    candidates: dict[str, dict[str, str]] = {}

    # 1. Seed paper titles first (top-2 per title)
    for group, queries in SEED_PAPER_QUERIES.items():
        for q in queries:
            try:
                hits = search_arxiv_api(q, max_results=2, delay_sec=args.search_delay)
                for h in hits:
                    aid = h["arxiv_id"]
                    if aid and aid not in candidates:
                        h["seed_group"] = group
                        candidates[aid] = h
            except Exception as exc:
                print(f"[WARN] Seed query failed ({q[:40]}): {exc}")

    # 2. Broad domain queries
    for q, max_res in EXTRA_DOMAIN_QUERIES:
        try:
            hits = search_arxiv_api(q, max_results=max_res, delay_sec=args.search_delay)
            for h in hits:
                aid = h["arxiv_id"]
                if aid and aid not in candidates:
                    h["seed_group"] = "domain_search"
                    candidates[aid] = h
        except Exception as exc:
            print(f"[WARN] Domain query failed ({q}): {exc}")

    print(f"Discovered {len(candidates)} unique candidate arXiv papers.")

    kept = 0
    skipped_no_tex = 0
    for aid, rec in candidates.items():
        if kept >= args.max_papers:
            break
        pdir = args.out_dir / aid
        existing_tex = list(pdir.rglob("*.tex")) if pdir.exists() else []
        if existing_tex and (pdir / "meta.json").exists():
            kept += 1
            continue

        try:
            res = download_arxiv_source(aid, args.out_dir, download_pdf=False, delay_sec=args.download_delay)
        except Exception as exc:
            print(f"[WARN] Download failed for {aid}: {exc}")
            continue

        tex_files = list(pdir.rglob("*.tex"))
        if not tex_files:
            skipped_no_tex += 1
            print(f"[SKIP] {aid} has no .tex files ({res['source_status']}); removing.")
            shutil.rmtree(pdir, ignore_errors=True)
            continue

        year_str = rec.get("published", "")[:4]
        year = int(year_str) if year_str.isdigit() else 2024
        authors_list = [a.strip() for a in rec.get("authors", "").split(",") if a.strip()]
        meta_payload = {
            "paper_id": aid,
            "title": rec["title"],
            "authors": authors_list,
            "year": year,
            "abstract": rec["summary"],
            "bibtex": _make_bibtex(rec, year),
            "arxiv_id": aid,
        }
        (pdir / "meta.json").write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        kept += 1
        print(f"[{kept}/{args.max_papers}] Collected {aid}: {rec['title'][:75]} (tex_files={len(tex_files)})")

    print(f"Done. Valid LaTeX papers collected: {kept} | Skipped PDF-only/no-tex: {skipped_no_tex}")


if __name__ == "__main__":
    main()
