"""Loader and evaluators for PaperScope Corpus 1 reasoning subtasks."""

from __future__ import annotations

import json
import re
from pathlib import Path

from scigraph_rl.reward.answer_verifier import verify_answer

from .m3sciqa_loader import BenchmarkSample


DEFAULT_REASONING_SUBTASKS = {
    "Figure-table-chart comparison",
    "Figure-table-chart reasoning",
    "Formula reasoning",
    "Algorithm reasoning",
}


def _extract_doc_ids(row: dict) -> list[str]:
    """Extract canonical paper IDs (OpenReview ID / arXiv ID / title) from PaperScope row."""
    raw = row.get("answer_docs_links") or row.get("source_papers") or row.get("papers") or []
    if isinstance(raw, str):
        raw = [raw]
    ids: list[str] = []
    for item in raw:
        s = str(item).strip()
        if not s:
            continue
        m = re.search(r"[?&]id=([^&]+)", s)
        if m:
            ids.append(m.group(1))
        else:
            ids.append(s)
    if not ids and isinstance(row.get("source_paper_obj"), dict):
        for art in row["source_paper_obj"].get("articles", []):
            title = str(art.get("title", "")).strip()
            if title:
                ids.append(title)
    return list(dict.fromkeys(ids))


def load_paperscope_reasoning(
    local_path: str | Path | None = None,
    subtasks: set[str] | list[str] | None = None,
    limit: int | None = None,
) -> list[BenchmarkSample]:
    """Load PaperScope `reasoning_corpus_1.jsonl` from local disk or HuggingFace `Youxll/PaperScope`."""
    if local_path is not None:
        lines = Path(local_path).read_text(encoding="utf-8").splitlines()
        raw_items = [json.loads(line) for line in lines if line.strip()]
    else:
        from datasets import load_dataset

        ds = load_dataset(
            "Youxll/PaperScope",
            data_files="reasoning_corpus_1.jsonl",
            split="train",
        )
        raw_items = [dict(row) for row in ds]

    allowed = {s.lower() for s in subtasks} if subtasks else None
    samples: list[BenchmarkSample] = []
    for idx, row in enumerate(raw_items):
        sub_task = str(row.get("subtask") or row.get("sub_task") or row.get("task") or row.get("type") or "")
        if allowed is not None and sub_task.lower() not in allowed:
            continue
        if limit is not None and len(samples) >= limit:
            break
        samples.append(
            BenchmarkSample(
                sample_id=str(row.get("id", f"paperscope_{idx}")),
                dataset="paperscope_corpus_1",
                sub_task=sub_task,
                question=str(row.get("question", "")),
                answer=row.get("answer", ""),
                gold_papers=_extract_doc_ids(row),
                extra={k: v for k, v in row.items() if k not in {"question", "answer"}},
            )
        )
    return samples


def evaluate_paperscope(
    pred_answers: list[str],
    pred_papers_list: list[list[str]],
    samples: list[BenchmarkSample],
) -> dict[str, float]:
    """Evaluate answers and retrieval; the frozen index contains titles/concept hubs only."""
    if not samples:
        return {"em": 0.0, "token_f1": 0.0, "paper_recall": 0.0, "paper_f1": 0.0, "mrr": 0.0}

    em_sum = 0.0
    f1_sum = 0.0
    rec_sum = 0.0
    pf1_sum = 0.0
    rr_sum = 0.0
    n = len(samples)

    for pred_ans, pred_papers, sample in zip(pred_answers, pred_papers_list, samples):
        em_sum += verify_answer(pred_ans, sample.answer, answer_type="exact")
        f1_sum += verify_answer(pred_ans, sample.answer, answer_type="token_f1")

        gold_set = set(sample.gold_papers)
        pred_set = set(pred_papers)
        rr_sum += next((1.0 / i for i, pid in enumerate(pred_papers, 1) if pid in gold_set), 0.0)
        if gold_set:
            tp = len(gold_set & pred_set)
            rec = tp / len(gold_set)
            prec = tp / len(pred_set) if pred_set else 0.0
            pf1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            rec, pf1 = 1.0, 1.0
        rec_sum += rec
        pf1_sum += pf1

    return {
        "em": round(em_sum / n, 4),
        "token_f1": round(f1_sum / n, 4),
        "paper_recall": round(rec_sum / n, 4),
        "paper_f1": round(pf1_sum / n, 4),
        "mrr": round(rr_sum / n, 4),
        "num_samples": float(n),
    }
