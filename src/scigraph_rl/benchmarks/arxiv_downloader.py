"""Polite arXiv API searcher and e-print (.tar.gz) + PDF downloader for domain papers."""

from __future__ import annotations

import io
import tarfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import requests


SEED_PAPER_QUERIES: dict[str, list[str]] = {
    "llm_routing": [
        "RouteLLM: Learning to Route LLMs with Preference Data",
        "RouterBench: A Benchmark for Multi-LLM Routing System",
        "Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing",
        "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance",
        "GraphRouter: A Graph-based Router for LLM Selections",
        "EmbedLLM: Learning Compact Representations of Large Language Models",
    ],
    "reasoning_retrieval": [
        "BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval",
        "ReasonIR: Training Retrievers for Reasoning-Intensive Tasks",
        "Rank1: Test-Time Compute for Reranking in Information Retrieval",
        "Search-R1: Training LLMs to Reason and Search Engines with Reinforcement Learning",
        "DeepRetrieval: Hacking Real Search Engines and Retrievers with Large Language Models via Reinforcement Learning",
        "Promptriever: Instruction-Trained Retrievers Can Be Prompted Like Language Models",
    ],
}

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def search_arxiv_api(
    query: str,
    max_results: int = 20,
    delay_sec: float = 3.0,
) -> list[dict[str, str]]:
    """Query export.arxiv.org API politely and return paper metadata records."""
    encoded_q = urllib.parse.quote(query)
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{encoded_q}"
        f"&start=0&max_results={int(max_results)}&sortBy=relevance&sortOrder=descending"
    )
    resp = requests.get(url, timeout=30.0, headers={"User-Agent": "scigraph_rl/0.1"})
    resp.raise_for_status()
    root = ET.fromstring(resp.text)

    records: list[dict[str, str]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
        arxiv_id = raw_id.rsplit("/", 1)[-1].split("v")[0]
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split())
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split())
        published = entry.findtext("atom:published", default="", namespaces=ATOM_NS)
        authors = [
            a.findtext("atom:name", default="", namespaces=ATOM_NS)
            for a in entry.findall("atom:author", ATOM_NS)
        ]
        records.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "summary": summary,
                "published": published,
                "authors": ", ".join(a for a in authors if a),
            }
        )
    if delay_sec > 0:
        time.sleep(delay_sec)
    return records


def _safe_extract_tar(tar_bytes: bytes, dest_dir: Path) -> bool:
    """Safely extract a tar/tar.gz archive guarding against path traversal."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe tar member path: {member.name}")
        tf.extractall(dest_dir)
    return True


def download_arxiv_source(
    arxiv_id: str,
    out_root: str | Path,
    download_pdf: bool = True,
    delay_sec: float = 3.0,
) -> dict[str, str]:
    """Download arXiv LaTeX e-print source (and optional PDF) into out_root/arxiv_id."""
    clean_id = arxiv_id.strip().split("v")[0]
    paper_dir = Path(out_root) / clean_id
    paper_dir.mkdir(parents=True, exist_ok=True)

    result = {"arxiv_id": clean_id, "dir": str(paper_dir), "source_status": "skipped", "pdf_status": "skipped"}
    headers = {"User-Agent": "scigraph_rl/0.1"}

    src_resp = requests.get(f"https://arxiv.org/e-print/{clean_id}", headers=headers, timeout=60.0)
    if src_resp.status_code == 200 and src_resp.content:
        try:
            _safe_extract_tar(src_resp.content, paper_dir)
            result["source_status"] = "extracted_tar"
        except tarfile.TarError:
            # Single .tex file or PDF returned directly by e-print endpoint
            if src_resp.content.lstrip().startswith(b"%PDF"):
                (paper_dir / f"{clean_id}.pdf").write_bytes(src_resp.content)
                result["source_status"] = "pdf_only"
            else:
                (paper_dir / "main.tex").write_bytes(src_resp.content)
                result["source_status"] = "single_tex"

    if download_pdf:
        pdf_path = paper_dir / f"{clean_id}.pdf"
        if not pdf_path.exists():
            if delay_sec > 0:
                time.sleep(delay_sec)
            pdf_resp = requests.get(f"https://arxiv.org/pdf/{clean_id}.pdf", headers=headers, timeout=60.0)
            if pdf_resp.status_code == 200 and pdf_resp.content.startswith(b"%PDF"):
                pdf_path.write_bytes(pdf_resp.content)
                result["pdf_status"] = "downloaded"
        else:
            result["pdf_status"] = "cached"

    if delay_sec > 0:
        time.sleep(delay_sec)
    return result
