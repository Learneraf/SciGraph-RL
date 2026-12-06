"""Loader and retrieval/QA evaluators for yale-nlp/M3SciQA."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BenchmarkSample:
    """Unified benchmark sample across M3SciQA and PaperScope."""

    sample_id: str
    dataset: str
    sub_task: str
    question: str
    answer: Any
    gold_papers: list[str] = field(default_factory=list)
    gold_nodes: list[str] = field(default_factory=list)
    anchor_paper: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _read_local_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("data", [])


def load_m3sciqa(
    split: str = "validation",
    local_path: str | Path | None = None,
    limit: int | None = None,
) -> list[BenchmarkSample]:
    """Load M3SciQA samples from a local JSON/JSONL file or HuggingFace `yale-nlp/M3SciQA`."""
    if local_path is not None:
        raw_items = _read_local_records(Path(local_path))
    else:
        from datasets import load_dataset

        ds = load_dataset("yale-nlp/M3SciQA", split=split)
        raw_items = [dict(row) for row in ds]

    samples: list[BenchmarkSample] = []
    for idx, row in enumerate(raw_items):
        if limit is not None and len(samples) >= limit:
            break
        raw_ref = (
            row.get("reference_arxiv_id")
            or row.get("supporting_papers")
            or row.get("gold_papers")
            or row.get("reference_papers")
            or []
        )
        gold_refs = [raw_ref] if isinstance(raw_ref, str) else list(raw_ref)
        sub_task = str(row.get("modal") or row.get("question_type") or row.get("type") or "multimodal_multi_doc")
        anchor = str(row.get("anchor_arxiv_id") or row.get("anchor_paper") or row.get("paper_id") or "")
        samples.append(
            BenchmarkSample(
                sample_id=str(row.get("id", f"m3sciqa_{idx}")),
                dataset="m3sciqa",
                sub_task=sub_task,
                question=str(row.get("question", "")),
                answer=row.get("answer", ""),
                gold_papers=[str(x) for x in gold_refs if str(x).strip()],
                anchor_paper=anchor,
                extra={k: v for k, v in row.items() if k not in {"question", "answer"}},
            )
        )
    return samples


def evaluate_m3sciqa_retrieval(
    ranked_papers_per_sample: list[list[str]],
    samples: list[BenchmarkSample],
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Preserve legacy metrics and separate reference-only and joint retrieval."""
    if not samples:
        return {"mrr": 0.0, "reference_only_mrr": 0.0, "joint_paper_recall": 0.0,
                **{f"recall@{k}": 0.0 for k in ks}}

    mrr_sum = 0.0
    recall_sums = {k: 0.0 for k in ks}
    evaluated = 0
    reference_rr_sum = 0.0
    joint_sum = 0.0
    joint_at_k = {k: 0.0 for k in ks}
    for ranked, sample in zip(ranked_papers_per_sample, samples):
        gold = set(sample.gold_papers)
        if not gold:
            continue
        evaluated += 1
        rr = 0.0
        for rank_idx, pid in enumerate(ranked, start=1):
            if pid in gold:
                rr = 1.0 / rank_idx
                break
        mrr_sum += rr
        references = gold - {sample.anchor_paper}
        reference_rr_sum += next((1.0 / i for i, pid in enumerate(ranked, 1) if pid in references), 0.0)
        # Joint recall is all-or-nothing: anchor AND every supporting paper.
        required = references | ({sample.anchor_paper} if sample.anchor_paper else set())
        joint_sum += float(bool(references) and required <= set(ranked))
        for k in ks:
            joint_at_k[k] += float(bool(references) and required <= set(ranked[:k]))
        for k in ks:
            hits = len(set(ranked[:k]) & gold)
            recall_sums[k] += hits / len(gold)

    denom = max(evaluated, 1)
    metrics = {"mrr": round(mrr_sum / denom, 4),
               "reference_only_mrr": round(reference_rr_sum / denom, 4),
               "joint_paper_recall": round(joint_sum / denom, 4),
               **{f"joint_paper_recall@{k}": round(joint_at_k[k] / denom, 4) for k in ks}}
    for k in ks:
        metrics[f"recall@{k}"] = round(recall_sums[k] / denom, 4)
    metrics["evaluated_samples"] = float(evaluated)
    return metrics
