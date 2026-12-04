"""Benchmark loaders and evaluators for M3SciQA, PaperScope, and domain arXiv collection."""

from .arxiv_downloader import SEED_PAPER_QUERIES, download_arxiv_source, search_arxiv_api
from .m3sciqa_loader import BenchmarkSample, evaluate_m3sciqa_retrieval, load_m3sciqa
from .paperscope_loader import evaluate_paperscope, load_paperscope_reasoning

__all__ = [
    "BenchmarkSample",
    "SEED_PAPER_QUERIES",
    "download_arxiv_source",
    "evaluate_m3sciqa_retrieval",
    "evaluate_paperscope",
    "load_m3sciqa",
    "load_paperscope_reasoning",
    "search_arxiv_api",
]
